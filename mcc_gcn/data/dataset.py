import time
import numpy as np
import torch
from torch.utils.data import Dataset
from torch_geometric.loader import DataLoader
from torch_geometric.data import Data
from tqdm import tqdm

from ..utils import load_dict_compressed


def _get_node_mask(graph_sizes, max_size=None):
    if max_size is None:
        max_size = np.max(graph_sizes)
    return np.array([
        np.pad(np.ones([s, 1]), ((0, max_size - s), (0, 0)), 'constant')
        for s in graph_sizes
    ], dtype=np.float32)


class GraphDataset(Dataset):
    """Builds graph-level features from CSV reaction tables + mol block dictionaries."""

    def __init__(self, table_path, mol_blocks_path, exclude_tags=None):
        with open(table_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        if lines and ',' in lines[0]:
            header = lines[0].strip().split(',')
            if any(h.isalpha() for h in header):
                lines = lines[1:]
        self.table = [line.strip().split(',') for line in lines if line.strip()]
        self.mol_blocks = load_dict_compressed(mol_blocks_path)
        self.exclude_tags = set(exclude_tags or ())
        self.data = []

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]
        if isinstance(sample, dict):
            return {
                k: torch.from_numpy(v).float() if isinstance(v, np.ndarray) else v
                for k, v in sample.items()
            }
        return sample

    def _process_one(self, items):
        from ..featurize import Coformer, Cocrystal
        tag = items[4]
        block1 = self.mol_blocks[items[0]]
        block2 = self.mol_blocks[items[1]]
        try:
            c1 = Coformer(block1)
            c2 = Coformer(block2)
            cc = Cocrystal(c1, c2)
            label = int(items[3])

            result = {'tags': tag, 'labels': label}
            result['subgraph_size'] = np.array([c1.atom_number, c2.atom_number])

            if self._adj_type:
                result['A'] = cc.CCGraphTensor(
                    t_type=self._adj_type, hbond=self._hbond,
                    pipi_stack=self._pipi_stack, contact=self._contact,
                )
                result['V'] = cc.VertexMatrix.feature_matrix()
            return result
        except Exception:
            print(f"Bad input sample: {tag}, skipped.")
            return None

    def _preprocess(self, max_graph_size=None):
        graph_sizes = np.array([a.shape[0] for a in self.A]).astype(np.int32)
        largest = max_graph_size or max(graph_sizes)

        V_padded, A_padded = [], []
        for i in range(len(self.V)):
            V_padded.append(np.pad(
                self.V[i].astype(np.float32),
                ((0, largest - self.V[i].shape[0]), (0, 0)), 'constant',
            ))
            A_padded.append(np.pad(
                self.A[i].astype(np.float32),
                ((0, largest - self.A[i].shape[0]), (0, 0),
                 (0, largest - self.A[i].shape[0])), 'constant',
            ))

        self.V = np.stack(V_padded)
        self.A = np.stack(A_padded)
        self.labels = self.labels.astype(np.int32)
        if hasattr(self, 'global_state'):
            self.global_state = self.global_state.astype(np.float32)
        self.masks = _get_node_mask(graph_sizes, max_size=largest)
        self.graph_size = graph_sizes
        self.subgraph_size = self.subgraph_size.astype(np.int32)

    def make_graph_dataset(
        self, A_type='OnlyCovalentBond', hbond=0, pipi_stack=0,
        contact=0, max_graph_size=None, save_name=None,
    ):
        self._adj_type = A_type
        self._hbond = hbond
        self._pipi_stack = pipi_stack
        self._contact = contact

        start = time.time()
        results = [
            self._process_one(items) for items in self.table
            if items[-1] not in self.exclude_tags
        ]
        results = [r for r in results if r is not None]
        if not results:
            raise ValueError("No valid data processed")

        attr_names = results[0].keys()
        attrs = {k: [] for k in attr_names}
        for sample in results:
            for key in attr_names:
                attrs[key].append(sample[key])

        for key in attrs:
            if key in ('labels', 'graph_size'):
                attrs[key] = np.array(attrs[key])
            else:
                shapes = [np.array(x).shape for x in attrs[key]]
                if len(set(str(s) for s in shapes)) == 1:
                    attrs[key] = np.array(attrs[key])
                else:
                    print(f"Warning: inconsistent shapes for {key}")

        self.__dict__.update(attrs)
        del results
        self._preprocess(max_graph_size=max_graph_size)

        if save_name:
            save_dict = {
                'V': self.V, 'A': self.A, 'labels': self.labels,
                'masks': self.masks, 'graph_size': self.graph_size,
                'tags': self.tags, 'subgraph_size': self.subgraph_size,
            }
            if hasattr(self, 'global_state'):
                save_dict['global_state'] = self.global_state
            np.savez(save_name, **save_dict)

        self.data = []
        for ix, tag in enumerate(self.tags):
            sample = {
                'V': self.V[ix], 'A': self.A[ix], 'label': self.labels[ix],
                'tag': tag, 'mask': self.masks[ix], 'graph_size': self.graph_size[ix],
                'subgraph_size': self.subgraph_size[ix],
            }
            if hasattr(self, 'global_state'):
                sample['global_state'] = self.global_state[ix]
            self.data.append(sample)

        for attr in ['V', 'A', 'labels', 'masks', 'graph_size', 'tags', 'subgraph_size']:
            self.__dict__.pop(attr, None)
        self.__dict__.pop('global_state', None)

        print(f"Elapsed Time: {time.time() - start:.2f} s")


class GraphDataLoader:
    """Loads pre-computed npz features and converts to PyG Data objects."""

    def __init__(self, npz_file=None, trim_padded_nodes=True, require_pair_keys=False, num_classes=None):
        self.pyg_data = []
        self.tags = []
        self.pair_keys = []
        self.directions = []
        self.has_pair_keys = False
        if npz_file is None:
            return

        with np.load(npz_file, allow_pickle=False) as data:
            V_ = data['V']
            A_ = data['A']
            labels_ = data['labels']
            tags_ = data['tags']
            masks_ = data['masks']
            graph_size_ = data['graph_size']
            has_pair_keys = 'pair_keys' in data
            pair_keys_ = data['pair_keys'] if has_pair_keys else None
            directions_ = data['directions'] if 'directions' in data else None
            global_state_ = data['global_state'] if 'global_state' in data else None
            subgraph_size_ = data['subgraph_size'] if 'subgraph_size' in data else None

        if not np.issubdtype(labels_.dtype, np.integer):
            raise ValueError(
                f"{npz_file} contains non-integer labels (dtype={labels_.dtype})."
            )
        if num_classes is not None and len(labels_) > 0:
            min_lbl = int(np.min(labels_))
            max_lbl = int(np.max(labels_))
            if min_lbl < 0 or max_lbl >= num_classes:
                raise ValueError(
                    f"{npz_file} labels [{min_lbl}, {max_lbl}] are out of range "
                    f"for num_classes={num_classes}."
                )

        if require_pair_keys and not has_pair_keys:
            raise ValueError(
                f"{npz_file} does not contain 'pair_keys'. Rebuild the dataset with "
                f"scripts/prepare_data.py to guarantee physical-pair isolation."
            )

        if has_pair_keys:
            stripped = [str(k).strip() for k in pair_keys_]
            if any(k == "" for k in stripped):
                raise ValueError(f"{npz_file} contains empty 'pair_keys' entries.")
            self.has_pair_keys = True
        else:
            stripped = None

        for ix in tqdm(range(len(tags_)), desc="Converting to PyG Data"):
            tag = str(tags_[ix])
            pair_key = stripped[ix] if stripped is not None else None
            sample = {
                'V': V_[ix], 'A': A_[ix], 'label': int(labels_[ix]),
                'tag': tag, 'pair_key': pair_key,
                'mask': masks_[ix], 'graph_size': int(graph_size_[ix]),
            }
            if global_state_ is not None:
                sample['global_state'] = global_state_[ix]
            if subgraph_size_ is not None:
                sample['subgraph_size'] = subgraph_size_[ix]

            self.tags.append(tag)
            if pair_key is not None:
                self.pair_keys.append(pair_key)
            if directions_ is not None:
                self.directions.append(str(directions_[ix]))
            self.pyg_data.append(self._to_pyg(sample, trim_padded_nodes=trim_padded_nodes))

    @staticmethod
    def _to_pyg(sample, trim_padded_nodes=True):
        V = sample['V']
        A = sample['A']
        mask = sample.get('mask')
        graph_size = sample.get('graph_size')

        if trim_padded_nodes:
            if graph_size is not None and int(graph_size) > 0:
                n_nodes = int(graph_size)
            elif mask is not None:
                n_nodes = int(np.sum(np.asarray(mask) > 0))
            else:
                n_nodes = V.shape[0]
            V = V[:n_nodes]
            A = A[:n_nodes, :, :n_nodes]
            if mask is not None:
                mask = mask[:n_nodes]

        x = torch.tensor(V, dtype=torch.float32)
        A_t = torch.tensor(A, dtype=torch.float32)
        edge_index = torch.nonzero(A_t.sum(1), as_tuple=False).t()
        edge_attr = A_t[edge_index[0], :, edge_index[1]].clone().detach()
        y = torch.tensor(sample['label'], dtype=torch.long)
        pyg_data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y)
        if mask is not None:
            pyg_data.mask = torch.tensor(mask, dtype=torch.float32)
        if sample.get('pair_key') is not None:
            pyg_data.pair_key = sample['pair_key']
        return pyg_data

    def get_dataloader(self, batch_size=32, shuffle=True):
        return DataLoader(self.pyg_data, batch_size=batch_size, shuffle=shuffle)
