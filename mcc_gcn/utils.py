import pickle
import gzip
import random
import numpy as np
import torch
import os
from io import StringIO

import requests
import cirpy
from rdkit import Chem
from rdkit.Chem import AllChem


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)


def save_dict_compressed(dict_data, file_path):
    with gzip.open(file_path, 'wb') as f:
        pickle.dump(dict_data, f)


def load_dict_compressed(file_path):
    with gzip.open(file_path, 'rb') as f:
        return pickle.load(f)


def smiles_to_standard(smiles):
    mol = Chem.MolFromSmiles(smiles, sanitize=False)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True)


def smiles_to_sdf_string(smiles):
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        mol = Chem.AddHs(mol)
        AllChem.EmbedMolecule(mol, randomSeed=42)
        AllChem.MMFFOptimizeMolecule(mol)
        sio = StringIO()
        writer = Chem.SDWriter(sio)
        writer.write(mol)
        writer.close()
        return sio.getvalue()
    except Exception as e:
        print(f"SMILES to SDF conversion error: {e}")
        return None


def _cas_to_smiles_pubchem(cas):
    headers = {
        'User-Agent': 'Mozilla/5.0',
        'Accept': 'application/json',
    }
    try:
        url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{cas}/cids/JSON"
        resp = requests.get(url, headers=headers, timeout=10)
        if resp.status_code != 200:
            return None
        cid = resp.json()['IdentifierList']['CID'][0]
        url2 = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid}/property/IsomericSMILES/JSON"
        resp2 = requests.get(url2, headers=headers, timeout=10)
        if resp2.status_code != 200:
            return None
        return resp2.json()['PropertyTable']['Properties'][0]['IsomericSMILES']
    except Exception:
        return None


def cas_to_smiles(cas):
    try:
        smiles = cirpy.resolve(cas, 'smiles')
        if smiles is None:
            smiles = _cas_to_smiles_pubchem(cas)
        if smiles is None:
            return None
        return smiles_to_standard(smiles)
    except Exception as e:
        print(f"Error with CAS {cas}: {e}")
        return None


def resolve_npz(data_path):
    """Resolve an existing .npz feature file (accepts path with or without `.npz`)."""
    base_path = data_path[:-4] if data_path.endswith('.npz') else data_path
    npz_path = base_path + '.npz'
    if os.path.exists(npz_path):
        print(f"Loading pre-computed features: {npz_path}")
        return npz_path
    raise FileNotFoundError(
        f"Feature file {npz_path} not found.\n"
        f"Build .npz features from your CSV dataset with scripts/prepare_data.py."
    )
