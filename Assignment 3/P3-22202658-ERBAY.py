"""EEE 443 Assignment 3: manual backpropagation on MNIST.
Install: python -m pip install numpy matplotlib python-docx
Run beside the original dataset ZIP: python P3-22202658-ERBAY.py
"""
import os
# Small matrix operations are faster without BLAS thread startup overhead.
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key] = '1'
import argparse, csv, io, time, zipfile
from pathlib import Path
import numpy as np
import matplotlib
# Use a non-interactive plotting backend to save figures without opening windows.
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from docx import Document
from docx.shared import Inches, Pt

# Locate the dataset and output directory relative to the Python script.
ROOT = Path(__file__).resolve().parent
# Use a fixed random seed for reproducible experiments.
SEED = 443

# Load the requested MNIST split directly from the nested ZIP archives.
def load(split):
    name = f'mnist_{split}.csv'
    with zipfile.ZipFile(ROOT / 'mnist data set.zip') as outer:
        with zipfile.ZipFile(io.BytesIO(outer.read(name + '.zip'))) as inner:
            with inner.open(name) as stream:
                data = np.loadtxt(stream, delimiter=',', dtype=np.uint8)
    # Check the expected number of images and columns (label + 784 pixels).
    assert data.shape == (60000 if split == 'train' else 10000, 785)
    # Normalize pixel intensities to [0, 1] and separate the digit labels.
    return data[:,1:].astype(np.float32)/255, data[:,0].astype(int)

# Construct the desired output vectors for the selected activation case.
def targets(y, case):
    # Case 1 uses bipolar targets; Case 2 uses binary targets.
    d = np.full((len(y),10), -1 if case == 1 else 0, dtype=np.float32)
    # Output neurons are ordered as 1, 2, ..., 9, 0; digit 0 maps to index 9.
    d[np.arange(len(y)), (y-1)%10] = 1
    return d

# Perform forward propagation through the hidden and output layers.
def forward(x,w,b,v,c,case):
    # Calculate the hidden-layer weighted sums, including biases.
    h = x @ w + b
    # Use tanh for Case 1 and ReLU for Case 2 in the hidden layer.
    h = np.tanh(h) if case == 1 else np.maximum(h,0)
    # Calculate the output-layer weighted sums.
    o = h @ v + c
    # Use tanh or sigmoid at the output; clip sigmoid inputs for numerical stability.
    o = np.tanh(o) if case == 1 else 1/(1+np.exp(-np.clip(o,-80,80)))
    return h,o

# Evaluate error, classification accuracy, class-wise mistakes and batched latency.
def evaluate(x,y,d,params,case):
    start = time.perf_counter()
    _,o = forward(x,*params,case)
    # Convert the index of the largest output activation back to a digit label.
    pred = (np.argmax(o,axis=1)+1)%10
    elapsed = time.perf_counter()-start
    wrong = pred != y
    # Return half the mean squared Euclidean error, accuracy, error counts and time per image.
    return float(np.mean(np.sum((d-o)**2,axis=1)/2)), float(100*np.mean(~wrong)), np.bincount(y[wrong],minlength=10), elapsed/len(y)

# Train and evaluate one experimental configuration from fresh initial weights.
def run(idx,n,case,eta,alpha,batch,epochs,train,test,out):
    x,y = train; xt,yt = test
    d,dt = targets(y,case),targets(yt,case)
    # Reset the random generator so equal-width configurations share initial weights.
    rng = np.random.default_rng(SEED)
    # Fresh initialization for every experiment; biases equal negative thresholds.
    # Initialize weights from a Gaussian distribution with mean 0 and standard deviation 0.1.
    w = rng.normal(0,.1,(784,n)).astype(np.float32)
    v = rng.normal(0,.1,(n,10)).astype(np.float32)
    b,c = np.zeros(n,np.float32),np.zeros(10,np.float32)
    # Store the trainable parameters and initialize their previous corrections to zero.
    params = [w,b,v,c]; velocity = [np.zeros_like(p) for p in params]
    history=[]; cpu=[]; start=time.perf_counter()
    for epoch in range(epochs):
        # Measure epoch CPU time and shuffle the training patterns before each epoch.
        tick=time.process_time(); order=rng.permutation(len(x))
        # Process one pattern at a time for B=1, or a mini-batch for B>1.
        for i in range(0,len(x),batch):
            ids=order[i:i+batch]; a=x[ids]; t=d[ids]
            h,o=forward(a,*params,case)
            # Negative loss gradients, computed before changing any weight.
            # Compute the output local gradient using the derivative of tanh or sigmoid.
            delta=(t-o)*(1-o*o if case==1 else o*(1-o))
            # Backpropagate the output delta through the current output weights.
            # Apply the hidden-layer derivative: 1-h^2 for tanh or an indicator for ReLU.
            hidden=(delta@v.T)*(1-h*h if case==1 else h>0)
            # Average the negative weight and bias gradients over the current batch.
            grads=[a.T@hidden/len(ids),hidden.mean(axis=0),h.T@delta/len(ids),delta.mean(axis=0)]
            for p,u,g in zip(params,velocity,grads):
                # Combine the previous correction with the current gradient and update the parameter.
                u *= alpha; u += eta*g; p += u
        # Evaluate the full training set using the updated weights at the end of each epoch.
        loss,acc,_,_=evaluate(x,y,d,params,case)
        # Record CPU time including training-set evaluation, along with error and accuracy.
        cpu.append(time.process_time()-tick); history.append((epoch+1,loss,acc))
        print(f'Run {idx:02d}, epoch {epoch+1}: E={loss:.6f}, train={acc:.2f}%',flush=True)
    # Measure elapsed wall-clock training time, excluding the final evaluation below.
    duration=time.perf_counter()-start
    # Evaluate the final network on both the training and the separate test set.
    tr=evaluate(x,y,d,params,case); te=evaluate(xt,yt,dt,params,case)
    # Measure individual-pattern inference rather than batched throughput.
    tick=time.perf_counter()
    for a in xt:
        _,o=forward(a,*params,case); np.argmax(o)
    infer=(time.perf_counter()-tick)/len(xt)
    # Save the epoch history as CSV and the error-versus-epoch curve as PNG.
    np.savetxt(out/f'run_{idx:02d}_history.csv',history,delimiter=',',header='epoch,error,accuracy',comments='')
    plt.figure(); plt.plot(np.array(history)[:,0],np.array(history)[:,1]); plt.xlabel('Epoch'); plt.ylabel('Average squared error'); plt.title(f'Run {idx}: N={n}, case={case}, eta={eta}, alpha={alpha}, B={batch}'); plt.tight_layout(); plt.savefig(out/f'run_{idx:02d}.png',dpi=150); plt.close()
    # Collect the final metrics and configuration for the summary and report.
    return dict(run=idx,n=n,case=case,eta=eta,alpha=alpha,batch=batch,epochs=epochs,train_error=tr[0],train_accuracy=tr[1],test_error=te[0],test_accuracy=te[1],cpu_epoch=float(np.mean(cpu)),duration=duration,inference=infer,train_wrong=tr[2],test_wrong=te[2])

# Generate the automatic Word report using the recorded experimental results.
def report(rows,out,smoke=False):
    doc=Document(); style=doc.styles['Normal']; style.font.name='Times New Roman'; style.font.size=Pt(11)
    doc.add_heading('EEE 443 — Assignment 3',0); doc.add_paragraph('Handwritten digit recognition using a multilayer neural network')
    if smoke: doc.add_paragraph('WORKFLOW TEST ONLY — reduced dataset and epoch count; not assignment results.')
    if not rows: doc.add_paragraph('METHODS DRAFT — full training results are pending. Running the Python script generates the completed report automatically.')
    doc.add_heading('1. Dataset and architecture',1)
    doc.add_paragraph('The MNIST dataset contains 60,000 training and 10,000 test images. Each 28 × 28 image is flattened into 784 inputs and divided by 255. The network contains one hidden layer of 400 or 800 neurons and ten output neurons. Output positions 1–10 represent digits 1–9 and 0, respectively. Both trainable layers contain biases, equivalent to negative thresholds.')
    doc.add_heading('2. Backpropagation',1)
    doc.add_paragraph('The forward pass is h = f(xW + b), o = g(hV + c). Case 1 uses tanh in both layers and bipolar targets; case 2 uses ReLU in the hidden layer and sigmoid in the output layer with binary targets. The predicted digit is (argmax(o) + 1) mod 10, using zero-based indexing.')
    doc.add_paragraph('The objective is E = (1/2P) Σₚ Σᵣ (dₚᵣ − oₚᵣ)². The output delta is δ = (d − o) ⊙ g′, and the hidden delta is ε = (δVᵀ) ⊙ f′. The derivatives are 1 − o² for tanh, o(1 − o) for sigmoid, and the indicator of positive input for ReLU. For a batch of size B, the negative gradients are Xᵀε/B and Hᵀδ/B; bias gradients are the corresponding mean deltas. Each parameter update is Δ = αΔprevious + ηG, followed by addition of Δ to the parameter. Online learning corresponds to B = 1.')
    doc.add_heading('3. Experimental procedure',1)
    doc.add_paragraph('Weights are independently initialized from a zero-mean Gaussian distribution with standard deviation 0.1; biases start at zero. Seed 443 is used for reproducibility, and the training order is shuffled each epoch. The default stopping criterion is 50 epochs, not a claim of convergence. Eight online configurations combine the two hidden widths, activation cases and learning coefficients. The best test accuracy determines the momentum experiment (α = 0.9). The better of these two configurations determines the batch experiments (B = 20 and 200). All runs start from fresh weights. Batch gradients are averaged. One seed is used per configuration, so variability across initializations is not estimated.')
    doc.add_heading('4. Results and discussion',1)
    if rows:
        best=max(rows,key=lambda r:r['test_accuracy']); doc.add_paragraph(f"The highest measured test accuracy was {best['test_accuracy']:.2f}% in run {best['run']}, with N={best['n']}, case {best['case']}, η={best['eta']}, α={best['alpha']} and B={best['batch']}. The corresponding training accuracy was {best['train_accuracy']:.2f}%. Test-based selection follows the assignment but means the selected test accuracy is not an independent final estimate.")
    else: doc.add_paragraph('The full-run report will contain measured errors, accuracies, class-wise misclassification counts, epoch counts, CPU time, wall-clock duration, inference latency and error curves. No numerical results are asserted before execution.')
    for r in rows:
        doc.add_heading(f"Run {r['run']}: N={r['n']}, case {r['case']}, η={r['eta']}, α={r['alpha']}, B={r['batch']}",2)
        doc.add_paragraph(f"Training error: {r['train_error']:.6f}; accuracy: {r['train_accuracy']:.2f}%. Test error: {r['test_error']:.6f}; accuracy: {r['test_accuracy']:.2f}%. Epochs: {r['epochs']}. Mean CPU seconds/epoch: {r['cpu_epoch']:.3f}; total training wall seconds: {r['duration']:.3f}; mean individual inference: {r['inference']*1e6:.2f} µs.")
        # Store misclassification counts separately for each digit in both datasets.
        t=doc.add_table(rows=3,cols=11); t.style='Table Grid'
        for i,vals in enumerate([['Digit']+list(range(10)),['Train']+list(r['train_wrong']),['Test']+list(r['test_wrong'])]):
            for j,val in enumerate(vals): t.cell(i,j).text=str(val)
        doc.add_picture(str(out/f"run_{r['run']:02d}.png"),width=Inches(4.8))
    doc.add_heading('5. Limitations',1); doc.add_paragraph('The 90% test accuracy target must be checked against actual full-run results. A fixed epoch limit does not establish mathematical convergence. Timing depends on hardware and includes training-set evaluation in the epoch CPU measurement.')
    doc.save(out/'Assignment_3_Report.docx')

# Run the full experimental sequence and save its outputs.
def main():
    # Use 50 epochs by default; smoke mode is only a reduced workflow test.
    p=argparse.ArgumentParser(); p.add_argument('--smoke',action='store_true'); p.add_argument('--epochs',type=int,default=50); args=p.parse_args()
    if args.epochs<1: p.error('epochs must be positive')
    out=ROOT/('smoke_outputs' if args.smoke else 'outputs'); out.mkdir(exist_ok=True)
    train,test=load('train'),load('test'); epochs=args.epochs
    if args.smoke: train=tuple(a[:100] for a in train); test=tuple(a[:50] for a in test); epochs=1
    rows=[]
    # Execute one configuration and update the summary after each completed run.
    def add(n,case,eta,alpha=0,batch=1):
        rows.append(run(len(rows)+1,n,case,eta,alpha,batch,epochs,train,test,out))
        with (out/'summary.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    # Run the eight online experiments for both widths, cases and learning coefficients.
    for case in (1,2):
        for n in (400,800):
            for eta in (.01,.05): add(n,case,eta)
    # Select the best online configuration by test accuracy and repeat with momentum 0.9.
    best=max(rows,key=lambda r:r['test_accuracy']); add(best['n'],best['case'],best['eta'],.9)
    # Choose the better of the selected online and momentum configurations.
    best=max((best,rows[-1]),key=lambda r:r['test_accuracy'])
    # Repeat the selected configuration with mini-batch sizes 20 and 200.
    for batch in (20,200): add(best['n'],best['case'],best['eta'],best['alpha'],batch)
    # Generate the Word report after all eleven experiments have completed.
    report(rows,out,args.smoke)

if __name__=='__main__': main()