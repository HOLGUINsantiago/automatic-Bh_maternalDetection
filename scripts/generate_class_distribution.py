import os
import re
import yaml
import pandas as pd
from collections import defaultdict


def find_phase_dirs(models_dir):
    if not os.path.isdir(models_dir):
        return []
    dirs = [d for d in os.listdir(models_dir) if os.path.isdir(os.path.join(models_dir, d))]
    phase_dirs = [d for d in dirs if d.startswith('phase_1_') or d.startswith('phase_2_')]
    return sorted(phase_dirs)


def load_split(path):
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def is_lbn(key):
    return 'LBN' in key


def is_cont(key):
    return 'CONT' in key


def analyze_phase(models_dir, phase_dir):
    split_path = os.path.join(models_dir, phase_dir, 'split.yaml')
    if not os.path.isfile(split_path):
        return None
    split = load_split(split_path)
    result_rows = []

    # collect class set
    class_set = set()
    # prepare aggregated counts per split
    for split_name in ['train', 'val', 'test']:
        records = split.get(split_name, [])
        total = len(records)
        cont = 0
        lbn = 0
        unknown = 0
        class_counts = defaultdict(int)

        for key in records:
            # records may be mapping key->dict or list of keys; in these split yaml files it's list of keys
            rec = None
            if isinstance(split[split_name], dict):
                rec = split[split_name].get(key)
            # determine CONT/LBN
            if is_lbn(key):
                lbn += 1
            elif is_cont(key):
                cont += 1
            else:
                unknown += 1

            label_path = None
            if isinstance(rec, dict):
                label_path = rec.get('label')
            # If rec was None, maybe records is list of keys but split has dict elsewhere; try lookup
            if label_path and os.path.isfile(label_path):
                try:
                    df = pd.read_csv(label_path, index_col=0)
                except Exception:
                    continue
                for col in df.columns:
                    class_set.add(col)
                    # Count frames where col>0
                    try:
                        cnt = int((pd.to_numeric(df[col], errors='coerce').fillna(0) > 0).sum())
                    except Exception:
                        cnt = 0
                    class_counts[col] += cnt

        row = {
            'phase_dir': phase_dir,
            'split': split_name,
            'total_videos': total,
            'cont_videos': cont,
            'lbn_videos': lbn,
            'unknown_videos': unknown,
        }
        row.update(class_counts)
        result_rows.append(row)

    return result_rows, class_set


def main():
    project_models = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'Maternal_auto_classification_train_deepethogram', 'models')
    if not os.path.isdir(project_models):
        # fallback to common path
        project_models = os.path.join(os.path.dirname(__file__), '..', 'Maternal_auto_classification_train_deepethogram', 'models')

    project_models = os.path.normpath(project_models)

    phase_dirs = find_phase_dirs(project_models)
    all_rows = []
    all_classes = set()

    for pdname in phase_dirs:
        res = analyze_phase(project_models, pdname)
        if res is None:
            continue
        rows, classes = res
        all_rows.extend(rows)
        all_classes.update(classes)

    # Build DataFrame with union of columns
    cols = ['phase_dir', 'split', 'total_videos', 'cont_videos', 'lbn_videos', 'unknown_videos'] + sorted(all_classes)
    out_rows = []
    for r in all_rows:
        out = {c: r.get(c, 0) for c in cols}
        out_rows.append(out)

    if not out_rows:
        print('No phase split data found.')
        return

    df = pd.DataFrame(out_rows, columns=cols)
    csv_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'class_distribution_summary.csv')
    df.to_csv(csv_path, index=False)
    print('Wrote CSV:', csv_path)

    # Create markdown README
    md_lines = [
        '# Class distribution by phase',
        '',
        'Resumen generado automáticamente a partir de los `split.yaml` de cada run de `models/phase_*`.',
        '',
        f'CSV resumen: {os.path.basename(csv_path)}',
        '',
    ]

    # Add short table summary
    for pdname in phase_dirs:
        md_lines.append(f'## {pdname}')
        # filter rows
        rows = [r for r in out_rows if r['phase_dir'] == pdname]
        if not rows:
            md_lines.append('No data')
            continue
        for r in rows:
            md_lines.append(f"- Split `{r['split']}`: total_videos={r['total_videos']}, CONT={r['cont_videos']}, LBN={r['lbn_videos']}, unknown={r['unknown_videos']}")
        md_lines.append('')

    md_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'CLASS_DISTRIBUTION.md')
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(md_lines))

    print('Wrote README:', md_path)


if __name__ == '__main__':
    main()
