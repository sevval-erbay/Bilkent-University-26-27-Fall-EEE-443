
"""EEE 443 Assignment 4: manual backpropagation on Fashion MNIST.
Install: python -m pip install numpy matplotlib
Run beside dataset-MNIST-fashion.zip: python P4-22202658-ERBAY.py
"""
import os

# Limit numerical libraries to single-threaded CPU execution.
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'

import argparse, csv, time, zipfile, pickle
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
SEED=443
CLASSES=['T-shirt/top','Trouser','Pullover','Dress','Coat','Sandal','Shirt','Sneaker','Bag','Ankle boot']

def load(split):
    # Read the original CSV directly from the supplied archive.
    with zipfile.ZipFile(ROOT/'dataset-MNIST-fashion.zip') as z:
        with z.open(f'mnist_fashion_{split}.csv') as f:
            first=f.readline()
            header=not first.split(b',')[0].strip().isdigit()
        with z.open(f'mnist_fashion_{split}.csv') as f:
            data=np.loadtxt(f,delimiter=',',dtype=np.uint8,skiprows=int(header))
    assert data.shape==(60000 if split=='train' else 10000,785)

    # Normalize pixel values to the interval [0,1].
    return data[:,1:].astype(np.float32)/255, data[:,0].astype(int)

def initialize(rng):
    # Biases represent negative thresholds; the output has no threshold.
    return [rng.normal(0,.1,(784,500)).astype(np.float32),np.zeros(500,np.float32),
            rng.normal(0,.1,(500,250)).astype(np.float32),np.zeros(250,np.float32),
            rng.normal(0,.1,(250,10)).astype(np.float32)]

def forward(x,p):
    w,b,v,c,u=p

    # First hidden layer: ReLU activation.
    h=np.maximum(x@w+b,0)

    # Second hidden layer: sigmoid with clipping to prevent overflow.
    s=1/(1+np.exp(-np.clip(h@v+c,-80,80)))

    # Output layer: numerically stable log-softmax.
    z=s@u
    z=z-z.max(axis=-1,keepdims=True)
    logp=z-np.log(np.exp(z).sum(axis=-1,keepdims=True))
    return h,s,logp

def gradients(x,y,p):
    # Output positions correspond to classes 1,...,9,0 as in P3.
    h,s,logp=forward(x,p)

    # Combined softmax and cross-entropy derivative: o-d.
    d=np.exp(logp); d[np.arange(len(y)),(y-1)%10]-=1

    # Backpropagate through the sigmoid layer.
    e=(d@p[4].T)*s*(1-s)

    # Backpropagate through the ReLU layer.
    q=(e@p[2].T)*(h>0)

    # Calculate mean weight and bias gradients over the batch.
    n=len(y)
    return [x.T@q/n,q.mean(axis=0),h.T@e/n,e.mean(axis=0),s.T@d/n]

def evaluate(data,p):
    x,y=data; loss=0.; correct=0; cm=np.zeros((10,10),int)

    # Chunked evaluation limits temporary memory usage.
    for i in range(0,len(y),1024):
        a=x[i:i+1024]; t=y[i:i+1024]
        _,_,lp=forward(a,p)

        # Cross-entropy is the negative log probability of the true class.
        loss-=float(lp[np.arange(len(t)),(t-1)%10].sum(dtype=np.float64))

        # Convert output indices back to the original class labels.
        pred=(lp.argmax(axis=1)+1)%10
        correct+=int((pred==t).sum())
        np.add.at(cm,(t,pred),1)
    return loss/len(y),100*correct/len(y),cm

def atomic_pickle(path,obj):
    # Write to a temporary file before replacing the checkpoint.
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f: pickle.dump(obj,f)
    tmp.replace(path)

def write_csv(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)

def run(idx,eta,alpha,batch,epochs,train,val,test,out,resume):
    rng=np.random.default_rng(SEED); p=initialize(rng)
    velocity=[np.zeros_like(a) for a in p]
    best=[a.copy() for a in p]; best_loss=float('inf'); reference=float('inf')
    best_epoch=wait=lr_wait=0; lr=eta; history=[]; duration=0.; reason='maximum epochs'
    ck=out/f'run_{idx:02d}_checkpoint.pkl'; config=(eta,alpha,batch,epochs,len(train[1]))

    # Restore the training state if a compatible checkpoint exists.
    if resume and ck.exists():
        with ck.open('rb') as f: state=pickle.load(f)
        if state['config']!=config: raise ValueError('Checkpoint configuration mismatch')
        p,velocity,best,best_loss,reference,best_epoch,wait,lr_wait,lr,history,duration,reason=(state[k] for k in ('p','velocity','best','best_loss','reference','best_epoch','wait','lr_wait','lr','history','duration','reason'))
        rng.bit_generator.state=state['rng_state']
    x,y=train

    for epoch in range(len(history)+1,epochs+1):
        if reason=='early stopping': break

        # Record elapsed time and CPU time separately.
        wall=time.perf_counter(); cpu=time.process_time(); used_lr=lr

        # Shuffle training patterns before each epoch.
        order=rng.permutation(len(y))
        for i in range(0,len(y),batch):
            ids=order[i:i+batch]
            grads=gradients(x[ids],y[ids],p)
            for a,u,g in zip(p,velocity,grads):
                # Momentum uses the previous correction; all gradients precede updates.
                if alpha==0:
                    a-=lr*g
                else:
                    u*=alpha; u-=lr*g; a+=u

        tr=evaluate(train,p); va=evaluate(val,p)
        if not np.isfinite(tr[0]) or not np.isfinite(va[0]):
            raise FloatingPointError(f'Nonfinite loss in run {idx}, epoch {epoch}')

        # Save parameters whenever validation loss reaches a new minimum.
        if va[0]<best_loss:
            best_loss=va[0]; best_epoch=epoch; best=[a.copy() for a in p]

        # Significant improvement is measured against the last significant minimum.
        if va[0]<reference-1e-4:
            reference=va[0]; wait=lr_wait=0
        else:
            wait+=1; lr_wait+=1

        # Reduce the learning coefficient after three epochs
        # without significant validation improvement.
        if lr_wait>=3:
            lr=max(1e-5,.9*lr); lr_wait=0

        # Stop after seven epochs without significant improvement.
        if wait>=7: reason='early stopping'

        elapsed=time.perf_counter()-wall; duration+=elapsed
        history.append(dict(epoch=epoch,train_loss=tr[0],validation_loss=va[0],train_accuracy=tr[1],validation_accuracy=va[1],learning_rate=used_lr,next_learning_rate=lr,cpu_seconds=time.process_time()-cpu,wall_seconds=elapsed))
        print(f'Run {idx:02d} epoch {epoch:02d}: train={tr[1]:.2f}% val={va[1]:.2f}% val_loss={va[0]:.6f} lr={used_lr:.6g} time={elapsed:.1f}s',flush=True)
        state=dict(config=config,p=p,velocity=velocity,best=best,best_loss=best_loss,reference=reference,best_epoch=best_epoch,wait=wait,lr_wait=lr_wait,lr=lr,history=history,duration=duration,reason=reason,rng_state=rng.bit_generator.state)
        atomic_pickle(ck,state)
        write_csv(out/f'run_{idx:02d}_history.csv',history)
        if reason=='early stopping': break

    # Evaluate the restored minimum-validation-loss model, not the final epoch.
    tr=evaluate(train,best); va=evaluate(val,best); te=evaluate(test,best)

    # Measure average inference time for individual test patterns.
    tick=time.perf_counter()
    for a in test[0]: np.argmax(forward(a,best)[2])
    inference=(time.perf_counter()-tick)/len(test[1])

    np.savez_compressed(out/f'run_{idx:02d}_weights.npz',*best)
    write_csv(out/f'run_{idx:02d}_history.csv',history)
    write_csv(out/f'run_{idx:02d}_class_errors.csv',[dict(label=i,class_name=CLASSES[i],train_wrong=int(tr[2][i].sum()-tr[2][i,i]),test_wrong=int(te[2][i].sum()-te[2][i,i])) for i in range(10)])

    for name,metrics in [('train',tr),('validation',va),('test',te)]:
        np.savetxt(out/f'run_{idx:02d}_{name}_confusion.csv',metrics[2],fmt='%d',delimiter=',')

    # Generate loss, accuracy and learning coefficient plots.
    ep=[r['epoch'] for r in history]
    for name,keys,ylabel in [('loss',['train_loss','validation_loss'],'Mean cross-entropy'),('accuracy',['train_accuracy','validation_accuracy'],'Accuracy (%)'),('learning_rate',['learning_rate'],'Learning rate')]:
        plt.figure()
        for k in keys: plt.plot(ep,[r[k] for r in history],label=k.replace('_',' '))
        plt.axvline(best_epoch,linestyle='--',label='Best validation epoch'); plt.xlabel('Epoch'); plt.ylabel(ylabel); plt.title(f'Run {idx}: eta={eta}, alpha={alpha}, B={batch}'); plt.legend(); plt.tight_layout(); plt.savefig(out/f'run_{idx:02d}_{name}.png',dpi=150); plt.close()

    return dict(run=idx,eta=eta,alpha=alpha,batch=batch,epochs_executed=len(history),best_epoch=best_epoch,stopping_reason=reason,train_loss=tr[0],validation_loss=va[0],test_loss=te[0],train_accuracy=tr[1],validation_accuracy=va[1],test_accuracy=te[1],final_learning_rate=history[-1]['learning_rate'],lr_reductions=sum(r['next_learning_rate']<r['learning_rate'] for r in history[:-1]),cpu_epoch=float(np.mean([r['cpu_seconds'] for r in history])),duration=duration,inference_seconds=inference)

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--smoke',action='store_true'); parser.add_argument('--resume',action='store_true'); parser.add_argument('--epochs',type=int,default=50); args=parser.parse_args()
    if args.epochs<1: parser.error('epochs must be positive')
    out=ROOT/('p4_smoke_outputs' if args.smoke else 'p4_outputs'); out.mkdir(exist_ok=True)
    x,y=load('train'); test=load('test')

    # Randomly reserve 10,000 patterns for validation
    # and use the remaining 50,000 for training.
    order=np.random.default_rng(SEED).permutation(len(y)); vi=order[:10000]; ti=order[10000:]

    # Use smaller datasets when checking basic program execution.
    if args.smoke: vi=vi[:40]; ti=ti[:100]; test=tuple(a[:40] for a in test)
    train=(x[ti],y[ti]); val=(x[vi],y[vi]); del x,y
    np.savez(out/'split_indices.npz',train=ti,validation=vi)
    epochs=1 if args.smoke else args.epochs
    rows=[]

    def add(eta,alpha,batch):
        rows.append(run(len(rows)+1,eta,alpha,batch,epochs,train,val,test,out,args.resume))
        write_csv(out/'summary.csv',rows)

    # Run the four online learning configurations required by Step 8.
    for eta in (.01,.05):
        for alpha in (0,.9): add(eta,alpha,1)

    # Test-based configuration selection is explicitly required by Step 10.
    best=max(rows,key=lambda r:r['test_accuracy'])

    # Repeat the best online configuration using batch learning.
    for batch in (20,200): add(best['eta'],best['alpha'],batch)

    print('Completed all six runs. Results:',out,flush=True)

if __name__=='__main__': main()
