import re
import glob
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

log_dir = os.path.join(os.path.dirname(__file__), 'results')
log_files = sorted(glob.glob(os.path.join(log_dir, 'train_*.log')))
if not log_files:
    print('No log files found in results/. Expected train_*.log')
    raise SystemExit(1)

epochs = []
losses = []

pattern = re.compile(r"Epoch\s*(\d{5}):\s*loss=([0-9.eE+-]+)")
for lf in log_files:
    with open(lf, 'r') as f:
        for line in f:
            m = pattern.search(line)
            if m:
                ep = int(m.group(1))
                loss = float(m.group(2))
                epochs.append(ep)
                losses.append(loss)

if not epochs:
    print('No epoch/loss patterns found in log files.')
    raise SystemExit(1)

# sort by epoch
pairs = sorted(zip(epochs, losses))
epochs_sorted, losses_sorted = zip(*pairs)

plt.figure(figsize=(6,4))
plt.plot(epochs_sorted, losses_sorted, '-o')
plt.xlabel('Epoch')
plt.ylabel('Training loss')
plt.title('Training loss vs Epoch')
plt.grid(True)
out_path = os.path.join(log_dir, 'loss_curve.png')
plt.savefig(out_path, dpi=200)
print('Saved loss curve to:', out_path)
