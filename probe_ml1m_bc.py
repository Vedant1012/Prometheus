import pickle
with open('artifacts/bc_training_data_ml1m.pkl', 'rb') as f:
    data = pickle.load(f)
s = data[0]
print(f'Type: {type(s)}')
print(f'Length: {len(s)}')
for i, elem in enumerate(s):
    if hasattr(elem, 'shape'):
        print(f'  [{i}] shape={elem.shape} dtype={elem.dtype}')
    elif isinstance(elem, (list, tuple)):
        print(f'  [{i}] list len={len(elem)} first_few={elem[:3]}')
    else:
        print(f'  [{i}] type={type(elem)} val={elem}')
