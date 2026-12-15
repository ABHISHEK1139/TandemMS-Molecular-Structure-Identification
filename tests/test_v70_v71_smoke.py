import json
import os
import ast
import pytest


def test_v70_metadata_and_ast():
    nb_path = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v70_kernel/casmi26-v70-480-neural-ensemble.ipynb'
    meta_path = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v70_kernel/kernel-metadata.json'

    assert os.path.isfile(nb_path), f"Notebook missing: {nb_path}"
    assert os.path.isfile(meta_path), f"Metadata missing: {meta_path}"

    with open(meta_path, encoding='utf-8') as f:
        meta = json.load(f)

    assert meta['id'] == 'abhishek6545/casmi26-apex-sota-v70-480-neural-ensemble'
    assert meta['enable_gpu'] is True
    assert meta['enable_internet'] is False
    assert "bgunshui/casmi26-scorer-train-public" in meta['kernel_sources']

    with open(nb_path, encoding='utf-8') as f:
        nb = json.load(f)

    assert len(nb['cells']) == 23
    for idx, cell in enumerate(nb['cells']):
        if cell['cell_type'] == 'code':
            source = ''.join(cell['source']) if isinstance(cell['source'], list) else cell['source']
            ast.parse(source)


def test_v71_metadata_and_ast():
    nb_path = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v71_kernel/casmi26-v71-ensemble-tautomer-sota.ipynb'
    meta_path = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v71_kernel/kernel-metadata.json'

    assert os.path.isfile(nb_path), f"Notebook missing: {nb_path}"
    assert os.path.isfile(meta_path), f"Metadata missing: {meta_path}"

    with open(meta_path, encoding='utf-8') as f:
        meta = json.load(f)

    assert meta['id'] == 'abhishek6545/casmi26-apex-sota-v71-ensemble-tautomer-sota'
    assert meta['enable_gpu'] is True
    assert meta['enable_internet'] is False
    assert "bgunshui/casmi26-scorer-train-public" in meta['kernel_sources']

    with open(nb_path, encoding='utf-8') as f:
        nb = json.load(f)

    assert len(nb['cells']) == 23
    for idx, cell in enumerate(nb['cells']):
        if cell['cell_type'] == 'code':
            source = ''.join(cell['source']) if isinstance(cell['source'], list) else cell['source']
            ast.parse(source)
