# -----------------------------------------------------------------------
# PURPOSE OF SCRIPT
# -----------------------------------------------------------------------
# This python script aims to develop and evaluate the performance of
# Support Vector Machines Learning (ML) algorithm in clasifying compounds
# as an alkane, alcohol, ester or carboxylic acid. The features of the
# dataset include SMILES, melting point, boiling point, molecular weight,
# hbond donors and hbond acceptors. 

# Import data handling and generation modules
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem import Descriptors

# chemical library used to generate data below
compounds = {
    # Alkanes
    "methane": "C",
    "ethane": "CC",
    "propane": "CCC",
    "butane": "CCCC",
    "pentane": "CCCCC",
    "hexane": "CCCCCC",
    "heptane": "CCCCCCC",
    "octane": "CCCCCCCC",
    "cyclohexane": "C1CCCCC1",
    "2,2,4-trimethylpentane": "CC(C)(C)CC(C)C",

    # Alcohols
    "methanol": "CO",
    "ethanol": "CCO",
    "propan-1-ol": "CCCO",
    "propan-2-ol": "CC(O)C",
    "butan-1-ol": "CCCCO",
    "butan-2-ol": "CCC(O)C",
    "2-methylpropan-1-ol": "CC(C)CO",
    "pentan-1-ol": "CCCCCO",
    "cyclohexanol": "OC1CCCCC1",
    "ethane-1,2-diol": "OCCO",

    # Esters
    "methyl methanoate": "COC=O",
    "methyl ethanoate": "COC(C)=O",
    "ethyl ethanoate": "CCOC(C)=O",
    "propyl ethanoate": "CCCOC(C)=O",
    "butyl ethanoate": "CCCCOC(C)=O",
    "methyl propanoate": "CCC(=O)OC",
    "ethyl propanoate": "CCOC(=O)CC",
    "methyl butanoate": "CCCC(=O)OC",
    "ethyl butanoate": "CCOC(=O)CCC",
    "dimethyl terephthalate": "COC(=O)c1ccc(C(=O)OC)cc1",

    # Carboxylic acids
    "methanoic acid": "OC=O",
    "ethanoic acid": "CC(O)=O",
    "propanoic acid": "CCC(O)=O",
    "butanoic acid": "CCCC(O)=O",
    "pentanoic acid": "CCCCC(O)=O",
    "hexanoic acid": "CCCCCC(O)=O",
    "octanoic acid": "CCCCCCCC(O)=O",
    "decanoic acid": "CCCCCCCCCC(O)=O",
    "dodecanoic acid": "CCCCCCCCCCCC(O)=O",
    "benzene-1,4-dicarboxylic acid": "OC(=O)c1ccc(C(O)=O)cc1",
}

smcode = ["C","CC","CCC","CCCC","CCCCC","CCCCCC","CCCCCCC","CCCCCCCC","C1CCCCC1","CC(C)(C)CC(C)C",
          "CO","CCO","CCCO","CC(O)C","CCCCO","CCC(O)C","CC(C)CO","CCCCCO","OC1CCCCC1","OCCO",
          "COC=O","COC(C)=O","CCOC(C)=O","CCCOC(C)=O","CCCCOC(C)=O","CCC(=O)OC","CCOC(=O)CC","CCCC(=O)OC","CCOC(=O)CCC","COC(=O)c1ccc(C(=O)OC)cc1",
          "OC=O","CC(O)=O","CCC(O)=O","CCCC(O)=O","CCCCC(O)=O","CCCCCC(O)=O","CCCCCCCC(O)=O","CCCCCCCCCC(O)=O","CCCCCCCCCCCC(O)=O","OC(=O)c1ccc(C(O)=O)cc1"]

labels = (0, 1, 2, 3)  # 0=alkane, 1=alcohol, 2=ester, 3=carboxylic acid

# -----------------------------------------------------------------------
# Step 1: Convert SMILES to Morgan Fingerprints
# -----------------------------------------------------------------------
# A Morgan fingerprint encodes the local chemical environment of each atom
# out to a given radius, producing a fixed-length binary bit vector.
# This is desired because numerical entries are more fitting as data type for models like SVM.
# Each bit represents the presence/absence of a particular circular substructure.
# Here, radius=2 (equivalent to ECFP4) and 1024 bits are used.
#
# NOTICE: The fingerprint for one molecule is a 1D array of length n_bits.
# To use it as features, each bit must become its own column in the DataFrame.
# We collect all fingerprints as rows of a 2D numpy array (shape: 40 x 1024),
# then build a DataFrame from it — giving us 1024 named feature columns.
# -----------------------------------------------------------------------

radius = 2
n_bits = 1024

def smiles_to_morgan(smiles, radius, n_bits):
    """Convert a SMILES string to a Morgan fingerprint as a 1D numpy array."""
    mol = Chem.MolFromSmiles(smiles)
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=n_bits)
    return np.array(fp)  # returns shape (n_bits,) — one value per bit

# Build a 2D array: one row per molecule, one column per fingerprint bit
smile_fp = np.array([smiles_to_morgan(s, radius, n_bits) for s in smcode])
# smile_fp.shape → (40, 1024)

print("------------------------------")
print("Morgan Fingerprint array shape (n_molecules x n_bits):")
print(smile_fp.shape)
print("------------------------------")

# Create a DataFrame with one column per fingerprint bit, clearly named
fp_col_names = [f"fp_bit_{i}" for i in range(n_bits)]
data = pd.DataFrame(smile_fp, columns=fp_col_names)

# -----------------------------------------------------------------------
# Step 2: Add melting point, boiling point, and RDKit descriptors
# -----------------------------------------------------------------------

data['melting point'] = [-161.5, -88.6, -42.1, -0.5, 36.1, 68.7, 98.4, 125.7, 80.7, 99.2,
                          64.7, 78.4, 97.2, 82.6, 117.7, 99.5, 107.9, 138.0, 161.1, 197.3,
                          31.5, 57.1, 77.1, 101.5, 126.1, 79.8, 99.1, 102.8, 121.6, 288.0,
                          100.8, 117.9, 141.2, 163.8, 186.1, 205.2, 239.7, 270.0, 299.0, None]

data['boiling point'] = [-182.5, -183.3, -187.7, -138.3, -129.7, -95.3, -90.6, -56.8, 6.5, -107.4,
                          -97.6, -114.1, -126.5, -89.5, -89.8, -114.7, -101.9, -77.6, 25.9, -13.0,
                          -100.0, -98.7, -83.6, -92.5, -77.9, -87.5, -73.9, -84.8, -93.7, 140.6,
                          8.3, 16.6, -20.5, -5.1, -33.6, -3.4, 16.5, 31.5, 43.8, None]

# Collect RDKit descriptors
mol_weight, hbond_don, hbond_acc = [], [], []
for smi in smcode:
    mol = Chem.MolFromSmiles(smi)
    mol_weight.append(Descriptors.MolWt(mol))
    hbond_don.append(Descriptors.NumHDonors(mol))
    hbond_acc.append(Descriptors.NumHAcceptors(mol))

data['mol weight']      = mol_weight
data['hbond donors']    = hbond_don
data['hbond acceptors'] = hbond_acc

# -----------------------------------------------------------------------
# Step 3: Add classification labels
# -----------------------------------------------------------------------
# Indices 0-9: alkane (0), 10-19: alcohol (1), 20-29: ester (2), 30-39: carboxylic acid (3)

target = []
for i in data.index:
    if i < 10:
        target.append(labels[0])
    elif i < 20:
        target.append(labels[1])
    elif i < 30:
        target.append(labels[2])
    else:
        target.append(labels[3])
data['labels'] = target

print("Current dataframe shape (rows x columns):", data.shape)
print("Non-fingerprint columns:", ['melting point', 'boiling point', 'mol weight',
                                    'hbond donors', 'hbond acceptors', 'labels'])
print("------------------------------")

# NOTICE: the last compound benzene-1,4-dicarboxylic acid has missing values for melting
# and boiling points. To resolve this and prevent issues down the line, we will drop that row.
data = data.dropna()

print("Final dataframe shape (rows x columns):", data.shape)
print("Non-fingerprint columns:", ['melting point', 'boiling point', 'mol weight',
                                    'hbond donors', 'hbond acceptors', 'labels'])
print("------------------------------")

# -----------------------------------------------------------------------
# Step 4: Shuffle, split features and labels, train/test split
# -----------------------------------------------------------------------

data = data.sample(frac=1, random_state=42).reset_index(drop=True)

feature_entries = data.drop('labels', axis=1).to_numpy()   # shape: (39, 1029)
target_entries  = data['labels'].to_numpy()                 # shape: (39,)

print("Feature matrix shape:", feature_entries.shape)
print("Target vector shape:", target_entries.shape)
print("------------------------------")

# -----------------------------------------------------------------------
# Step 5: SVM classification
# -----------------------------------------------------------------------

from sklearn.model_selection import train_test_split
from sklearn import svm, metrics

X_train, X_test, y_train, y_test = train_test_split(
    feature_entries, target_entries, test_size=0.4, random_state=109
)

clf = svm.SVC(kernel='linear')
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

print("SVM Classification Results")
print("------------------------------")
print("Accuracy:", metrics.accuracy_score(y_test, y_pred))
print("\nDetailed Classification Report:")
print(metrics.classification_report(
    y_test, y_pred,
    target_names=['alkane', 'alcohol', 'ester', 'carboxylic acid']
))
print("------------------------------")

# -----------------------------------------------------------------------
# Step 6: Takeaways
# -----------------------------------------------------------------------
print('''Main takeaways and next steps:
       (1) The current accuracy and other classification metrics indicate
           a near perfect model performance. This is due to the small size
           of the dataset.
       (2) A more realistic model will include a larger compound library.
           More features will likely be helpful, but even the 6 already
           included will remain fine, as long as there are more row entries
           that aid the model in tackling edge cases and less structurally
           distinct molecules
       (3) A good rule of thumb: you want at least 10 to 20 samples per feature 
           for an SVM to generalize reliably. Keep this in mind while implementing
           improvements.''')
