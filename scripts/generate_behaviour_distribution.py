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


def analyze_phase_behaviours(models_dir, phase_dir):
    """Analyze behaviour distribution for a phase."""
    split_path = os.path.join(models_dir, phase_dir, 'split.yaml')
    if not os.path.isfile(split_path):
        return None
    
    split = load_split(split_path)
    result_rows = []
    all_classes = set()

    # Process each split (train, val, test)
    for split_name in ['train', 'val', 'test']:
        records = split.get(split_name, {})
        
        # Aggregate behaviour counts across all videos in this split
        behaviour_counts = defaultdict(int)
        total_frames = 0
        total_videos = 0
        
        if isinstance(records, dict):
            for key, rec in records.items():
                if not isinstance(rec, dict):
                    continue
                label_path = rec.get('label')
                if not label_path:
                    continue
                
                # Convert E:\ paths to current project root
                if 'E:\\LBN' in label_path:
                    label_path = label_path.replace('E:\\LBN', 'g:\\LBN')
                
                if not os.path.isfile(label_path):
                    continue
                
                total_videos += 1
                
                try:
                    df = pd.read_csv(label_path, index_col=0)
                except Exception:
                    continue
                
                # Count frames per behaviour (column > 0)
                for col in df.columns:
                    all_classes.add(col)
                    try:
                        # Count frames where this behaviour is active (value > 0)
                        count = int((pd.to_numeric(df[col], errors='coerce').fillna(0) > 0).sum())
                        behaviour_counts[col] += count
                    except Exception:
                        pass
                
                # Count total frames
                total_frames += len(df)
        
        # Create a row for this split
        row = {
            'phase_dir': phase_dir,
            'split': split_name,
            'total_videos': total_videos,
            'total_frames': total_frames,
        }
        row.update(behaviour_counts)
        result_rows.append(row)

    return result_rows, all_classes


def main():
    # Find models directory
    project_models = os.path.normpath(os.path.join(
        os.path.dirname(__file__), 
        '..', 
        'Maternal_auto_classification_train_deepethogram', 
        'models'
    ))
    
    if not os.path.isdir(project_models):
        print(f'Models directory not found: {project_models}')
        return

    phase_dirs = find_phase_dirs(project_models)
    all_rows = []
    all_classes = set()

    for pdname in phase_dirs:
        res = analyze_phase_behaviours(project_models, pdname)
        if res is None:
            continue
        rows, classes = res
        all_rows.extend(rows)
        all_classes.update(classes)

    if not all_rows:
        print('No phase split data found.')
        return

    # Build DataFrame
    cols = ['phase_dir', 'split', 'total_videos', 'total_frames'] + sorted(all_classes)
    out_rows = []
    for r in all_rows:
        out = {c: r.get(c, 0) for c in cols}
        out_rows.append(out)

    df = pd.DataFrame(out_rows, columns=cols)
    
    # Save CSV
    project_root = os.path.dirname(project_models)
    csv_path = os.path.join(project_root, 'behaviour_distribution_summary.csv')
    df.to_csv(csv_path, index=False)
    print(f'Wrote CSV: {csv_path}')

    # Create markdown README
    md_lines = [
        '# Behaviour distribution by phase',
        '',
        'Resumen automático de la distribución de comportamientos (clases de etiqueta) por fase de training.',
        '',
        f'CSV resumen: `{os.path.basename(csv_path)}`',
        '',
        '## Significado de las columnas',
        '- `phase_dir`: Nombre del directorio de la fase (phase_1 o phase_2).',
        '- `split`: Conjunto de datos (train, val, test).',
        '- `total_videos`: Número de videos en este split.',
        '- `total_frames`: Número total de frames en este split.',
        '- Columnas de comportamiento: Número de frames donde ese comportamiento está activo (valor > 0).',
        '',
    ]

    # Add summary table for each phase
    for pdname in phase_dirs:
        rows = [r for r in out_rows if r['phase_dir'] == pdname]
        if not rows:
            continue
        
        md_lines.append(f'## {pdname}')
        md_lines.append('')
        
        for r in rows:
            md_lines.append(f"### Split: `{r['split']}`")
            md_lines.append(f"- Total videos: {r['total_videos']}")
            md_lines.append(f"- Total frames: {r['total_frames']}")
            
            # List behaviour counts
            behaviour_counts = {k: v for k, v in r.items() if k not in ['phase_dir', 'split', 'total_videos', 'total_frames']}
            if behaviour_counts:
                md_lines.append('- Comportamientos:')
                for behaviour, count in sorted(behaviour_counts.items(), key=lambda x: -x[1]):
                    if count > 0:
                        pct = 100.0 * count / r['total_frames'] if r['total_frames'] > 0 else 0
                        md_lines.append(f'  - `{behaviour}`: {count} frames ({pct:.1f}%)')
            md_lines.append('')

    md_path = os.path.join(project_root, 'BEHAVIOUR_DISTRIBUTION.md')
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(md_lines))

    print(f'Wrote README: {md_path}')


if __name__ == '__main__':
    main()
