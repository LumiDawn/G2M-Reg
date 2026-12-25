from pathlib import Path
from .indoor import ThreeDMatchDataset, ThreeDLoMatchDataset
from .kitti import KITTIPairDataset


def build_dataset(config, descriptor, data_root):
    root = Path(data_root).expanduser().resolve()
    if config['dataset'] == 'kitti':
        root = root / f'{descriptor}_test'
    cfg = dict(root=str(root), descriptor=descriptor,
               normalize_features=descriptor == 'fpfh',
               num_node=config['num_node'], seed=config['seed'])
    cls = {'3dmatch': ThreeDMatchDataset, '3dlomatch': ThreeDLoMatchDataset,
           'kitti': KITTIPairDataset}[config['dataset']]
    dataset = cls(cfg, root)
    if not len(dataset):
        raise ValueError('No evaluation pairs found')
    return dataset
