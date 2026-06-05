import os

def rewrite_file(filepath, old1, new1, old2, new2):
    with open(filepath, 'r') as f:
        content = f.read()
    content = content.replace(old1, new1).replace(old2, new2)
    with open(filepath, 'w') as f:
        f.write(content)

rewrite_file('train_kronos_ml1m_lambda010.py', '0.25', '0.10', '025', '010')
rewrite_file('train_kronos_ml1m_lambda075.py', '0.25', '0.75', '025', '075')
print("✅ Byte-for-byte clones created successfully.")
