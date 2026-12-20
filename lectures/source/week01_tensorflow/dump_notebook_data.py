"""Run Notebook 02 up to the baseline network and save the measured curves for the PDF figures.
Usage: python dump_notebook_data.py NOTEBOOK.ipynb OUT.npz   (needs TensorFlow)"""
import json, sys, matplotlib; matplotlib.use('Agg')
import numpy as np
g = {'__name__': '__main__'}
for c in json.load(open(sys.argv[1], encoding='utf8'))['cells']:
    if c['cell_type'] == 'code': exec(compile(''.join(c['source']), c['id'], 'exec'), g); g['plt'].close('all')
    if c['id'] == 'd2975e4f': break
b = g['baseline']; d = b['data']; e = b['end_epoch_history']
xp = np.linspace(0, 1, 401, dtype=np.float32).reshape(-1, 1)
np.savez(sys.argv[2], x_fine=g['x_fine'], before=g['before'], after=g['after'], hidden=g['hidden'], c_out=g['c_out'], d_out=g['d_out'], x_small=g['x_small'], y_small=g['y_small'],
         tiny_loss=g['tiny_history'].history['loss'], online=b['history'].history['loss'], train=e['train_mse'], val=e['val_mse'], xp=xp, net=b['model'](xp).numpy(), **{k: d[k] for k in d})
print({k: v for k, v in b['summary'].items()}, 'tiny', g['tiny_history'].history['loss'][0], g['tiny_history'].history['loss'][-1])
