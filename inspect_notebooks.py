import json

for nb_file in ['notebooks/02_eda_and_funnel_analysis.ipynb', 'notebooks/03_ml_dropoff_predictor.ipynb']:
    nb = json.load(open(nb_file, 'r', encoding='utf-8'))
    print(f"\nFILE: {nb_file} | Total cells: {len(nb['cells'])}")
    for i, c in enumerate(nb['cells']):
        ct = c['cell_type']
        src = ''.join(c['source'])
        first_line = src.split('\n')[0][:90] if src else '(empty)'
        print(f"  {i} [{ct[:4]}]: {first_line}")
