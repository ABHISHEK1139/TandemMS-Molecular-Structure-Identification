import torch

print('PyTorch version:', torch.__version__, 'CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('Device name:', torch.cuda.get_device_name(0))
    print('VRAM total:', torch.cuda.get_device_properties(0).total_memory / 1e9, 'GB')

for pkg in ['torch_geometric', 'dgl', 'torch_scatter', 'torch_sparse', 'gensim', 'matchms']:
    try:
        __import__(pkg)
        print(f'{pkg}: available')
    except ImportError:
        print(f'{pkg}: NOT installed')
