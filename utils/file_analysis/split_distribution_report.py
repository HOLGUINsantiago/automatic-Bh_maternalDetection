import argparse
import os
from collections import Counter
from datetime import datetime

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import yaml


def parse_condition(record_name):
    upper = record_name.upper()
    if 'CONT' in upper:
        return 'CONT'
    if 'LBN' in upper:
        return 'LBN'
    return 'UNK'


def find_label_file(record_dir):
    if not os.path.isdir(record_dir):
        return None

    candidates = [f for f in os.listdir(record_dir) if f.endswith('_labels.csv')]
    if not candidates:
        return None

    candidates.sort()
    return os.path.join(record_dir, candidates[0])


def load_project_classes(project_path):
    config_file = os.path.join(project_path, 'project_config.yaml')
    with open(config_file, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    return cfg['project']['class_names']


def build_record_cache(data_path, class_names):
    cache = {}
    issues = []

    for record in sorted(os.listdir(data_path)):
        record_dir = os.path.join(data_path, record)
        if not os.path.isdir(record_dir):
            continue

        label_file = find_label_file(record_dir)
        if label_file is None:
            issues.append({'record': record, 'reason': 'missing_label_file'})
            continue

        try:
            df = pd.read_csv(label_file, index_col=0)
        except Exception as exc:
            issues.append({'record': record, 'reason': f'csv_read_error: {exc}'})
            continue

        for cls in class_names:
            if cls not in df.columns:
                df[cls] = 0

        df = df[class_names].fillna(0)

        try:
            positives = (df == 1).sum(axis=0).astype('int64')
        except Exception as exc:
            issues.append({'record': record, 'reason': f'count_error: {exc}'})
            continue

        cache[record] = {
            'positives': positives,
            'frames': int(len(df)),
            'condition': parse_condition(record),
            'label_file': label_file,
        }

    issues_df = pd.DataFrame(issues)
    if issues_df.empty:
        issues_df = pd.DataFrame(columns=['record', 'reason'])

    return cache, issues_df


def load_split_file(split_file):
    with open(split_file, 'r', encoding='utf-8') as f:
        split = yaml.safe_load(f)

    return {
        'train': split.get('train', []),
        'val': split.get('val', []),
        'test': split.get('test', []),
    }


def make_grouped_bar(df, title, ylabel, output_file, use_log=False):
    subsets = ['train', 'val', 'test']
    colors = {'train': '#1f77b4', 'val': '#ff7f0e', 'test': '#2ca02c'}

    x = range(len(df.index))
    width = 0.25

    fig, ax = plt.subplots(figsize=(18, 8))
    for i, subset in enumerate(subsets):
        vals = df[subset].values if subset in df.columns else [0] * len(df.index)
        offsets = [k + (i - 1) * width for k in x]
        ax.bar(offsets, vals, width=width, label=subset, color=colors[subset])

    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xticks(list(x))
    ax.set_xticklabels(df.index.tolist(), rotation=45, ha='right')
    if use_log:
        ax.set_yscale('log')
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_file, dpi=140)
    plt.close(fig)


def make_simple_bar(series, title, ylabel, output_file, color='#4c78a8'):
    fig, ax = plt.subplots(figsize=(9, 5))
    series.plot(kind='bar', ax=ax, color=color)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel('')
    ax.tick_params(axis='x', rotation=0)
    fig.tight_layout()
    fig.savefig(output_file, dpi=140)
    plt.close(fig)


def make_stacked_bar(df, title, ylabel, output_file):
    fig, ax = plt.subplots(figsize=(9, 5))
    df.plot(kind='bar', stacked=True, ax=ax)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel('')
    ax.tick_params(axis='x', rotation=0)
    fig.tight_layout()
    fig.savefig(output_file, dpi=140)
    plt.close(fig)


def _split_sort_key(split_name):
    suffix = split_name.split('_')[-1]
    return int(suffix) if suffix.isdigit() else split_name


def make_behavior_evolution_plot(evolution_df, subset, output_root):
    """Create evolution plots of per-behavior positive frames across split files."""
    subset_upper = subset.upper()
    csv_file = os.path.join(output_root, f'evolution_{subset}_by_behavior.csv')
    evolution_df.to_csv(csv_file)

    fig, ax = plt.subplots(figsize=(14, 7))
    for behavior in evolution_df.columns:
        ax.plot(evolution_df.index, evolution_df[behavior].values, marker='o', linewidth=1.8, label=behavior)
    ax.set_title(f'Evolution of positive frames in {subset_upper} by behavior')
    ax.set_ylabel('positive frames')
    ax.set_xlabel('split file')
    ax.tick_params(axis='x', rotation=35)
    ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1.0), fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(output_root, f'line_evolution_{subset}_by_behavior.png'), dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(14, 7))
    for behavior in evolution_df.columns:
        vals = evolution_df[behavior].values
        safe_vals = [max(1, int(v)) for v in vals]
        ax.plot(evolution_df.index, safe_vals, marker='o', linewidth=1.8, label=behavior)
    ax.set_title(f'Evolution of positive frames in {subset_upper} by behavior (log scale)')
    ax.set_ylabel('positive frames (log)')
    ax.set_xlabel('split file')
    ax.set_yscale('log')
    ax.tick_params(axis='x', rotation=35)
    ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1.0), fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(output_root, f'line_evolution_{subset}_by_behavior_log.png'), dpi=140)
    plt.close(fig)


def analyze_one_split(split_name, split_data, cache, class_names, output_root):
    split_dir = os.path.join(output_root, split_name)
    os.makedirs(split_dir, exist_ok=True)

    subset_names = ['train', 'val', 'test']
    behavior_counts = pd.DataFrame(0, index=class_names, columns=subset_names, dtype='int64')
    total_frames = Counter({k: 0 for k in subset_names})
    n_records = Counter({k: 0 for k in subset_names})
    condition_counts = {k: Counter() for k in subset_names}
    missing_records = []

    overlap_checks = {
        'train_val_overlap': len(set(split_data['train']) & set(split_data['val'])),
        'train_test_overlap': len(set(split_data['train']) & set(split_data['test'])),
        'val_test_overlap': len(set(split_data['val']) & set(split_data['test'])),
    }

    for subset in subset_names:
        records = split_data.get(subset, [])
        n_records[subset] = len(records)

        for record in records:
            if record not in cache:
                missing_records.append({'subset': subset, 'record': record, 'reason': 'not_in_cache_or_missing_label'})
                continue

            stats = cache[record]
            behavior_counts[subset] += stats['positives']
            total_frames[subset] += stats['frames']
            condition_counts[subset][stats['condition']] += 1

    behavior_counts.to_csv(os.path.join(split_dir, 'behavior_positive_frames.csv'))

    behavior_pct = behavior_counts.copy().astype(float)
    for subset in subset_names:
        col_sum = behavior_pct[subset].sum()
        if col_sum > 0:
            behavior_pct[subset] = behavior_pct[subset] / col_sum
    behavior_pct.to_csv(os.path.join(split_dir, 'behavior_positive_fraction_within_split.csv'))

    pd.DataFrame({'split': subset_names, 'records': [n_records[s] for s in subset_names]}).to_csv(
        os.path.join(split_dir, 'split_sizes_records.csv'), index=False
    )
    pd.DataFrame({'split': subset_names, 'frames': [total_frames[s] for s in subset_names]}).to_csv(
        os.path.join(split_dir, 'split_sizes_frames.csv'), index=False
    )

    cond_df = pd.DataFrame(index=subset_names)
    for cond in ['CONT', 'LBN', 'UNK']:
        cond_df[cond] = [condition_counts[s][cond] for s in subset_names]
    cond_df.to_csv(os.path.join(split_dir, 'condition_counts_records.csv'))

    missing_df = pd.DataFrame(missing_records)
    if missing_df.empty:
        missing_df = pd.DataFrame(columns=['subset', 'record', 'reason'])
    missing_df.to_csv(os.path.join(split_dir, 'missing_records.csv'), index=False)

    overlap_df = pd.DataFrame([overlap_checks])
    overlap_df.to_csv(os.path.join(split_dir, 'overlap_checks.csv'), index=False)

    make_grouped_bar(
        behavior_counts,
        title=f'{split_name}: Positive frames by behavior and subset',
        ylabel='positive frames',
        output_file=os.path.join(split_dir, 'bar_behavior_positive_frames.png'),
        use_log=False,
    )

    make_grouped_bar(
        behavior_counts,
        title=f'{split_name}: Positive frames by behavior and subset (log scale)',
        ylabel='positive frames (log)',
        output_file=os.path.join(split_dir, 'bar_behavior_positive_frames_log.png'),
        use_log=True,
    )

    make_grouped_bar(
        behavior_pct,
        title=f'{split_name}: Behavior proportion within each subset',
        ylabel='fraction of positive frames',
        output_file=os.path.join(split_dir, 'bar_behavior_fraction_within_split.png'),
        use_log=False,
    )

    make_simple_bar(
        pd.Series({s: total_frames[s] for s in subset_names}),
        title=f'{split_name}: Total labeled frames by subset',
        ylabel='frames',
        output_file=os.path.join(split_dir, 'bar_total_frames_per_subset.png'),
        color='#7f7f7f',
    )

    make_simple_bar(
        pd.Series({s: n_records[s] for s in subset_names}),
        title=f'{split_name}: Number of records by subset',
        ylabel='records',
        output_file=os.path.join(split_dir, 'bar_records_per_subset.png'),
        color='#9467bd',
    )

    make_stacked_bar(
        cond_df,
        title=f'{split_name}: Condition balance (record count)',
        ylabel='records',
        output_file=os.path.join(split_dir, 'bar_condition_stacked.png'),
    )

    summary = {
        'split_name': split_name,
        'train_records': n_records['train'],
        'val_records': n_records['val'],
        'test_records': n_records['test'],
        'train_frames': total_frames['train'],
        'val_frames': total_frames['val'],
        'test_frames': total_frames['test'],
        'missing_records': int(len(missing_records)),
        'train_val_overlap': overlap_checks['train_val_overlap'],
        'train_test_overlap': overlap_checks['train_test_overlap'],
        'val_test_overlap': overlap_checks['val_test_overlap'],
    }

    return summary


def main():
    parser = argparse.ArgumentParser(description='Audit train/val/test behavior distribution from DEG split YAML files.')
    parser.add_argument('--project-path', default=r'G:\LBN\Maternal_auto_classification_train_deepethogram')
    parser.add_argument('--splits-dir', default=None, help='Defaults to <project-path>/SPLITS')
    parser.add_argument('--output-dir', default=None, help='Defaults to <splits-dir>/distribution_report_<timestamp>')
    parser.add_argument('--split-file', default=None, help='Optional single split file name, e.g. split_4.yaml')
    args = parser.parse_args()

    project_path = os.path.abspath(args.project_path)
    splits_dir = os.path.abspath(args.splits_dir) if args.splits_dir else os.path.join(project_path, 'SPLITS')
    data_path = os.path.join(project_path, 'DATA')

    if not os.path.isdir(project_path):
        raise FileNotFoundError(f'project path not found: {project_path}')
    if not os.path.isdir(splits_dir):
        raise FileNotFoundError(f'splits dir not found: {splits_dir}')
    if not os.path.isdir(data_path):
        raise FileNotFoundError(f'data dir not found: {data_path}')

    class_names = load_project_classes(project_path)

    cache, cache_issues = build_record_cache(data_path, class_names)

    if args.output_dir:
        output_root = os.path.abspath(args.output_dir)
    else:
        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_root = os.path.join(splits_dir, f'distribution_report_{ts}')

    os.makedirs(output_root, exist_ok=True)

    cache_issues.to_csv(os.path.join(output_root, 'cache_issues.csv'), index=False)

    if args.split_file:
        split_files = [os.path.join(splits_dir, args.split_file)]
    else:
        split_files = [
            os.path.join(splits_dir, f)
            for f in sorted(os.listdir(splits_dir))
            if f.endswith('.yaml')
        ]

    if not split_files:
        raise RuntimeError(f'no split yaml files found in {splits_dir}')

    summary_rows = []
    behavior_counts_by_split = {}
    for split_file in split_files:
        split_name = os.path.splitext(os.path.basename(split_file))[0]
        split_data = load_split_file(split_file)
        summary = analyze_one_split(split_name, split_data, cache, class_names, output_root)
        summary_rows.append(summary)
        behavior_csv = os.path.join(output_root, split_name, 'behavior_positive_frames.csv')
        behavior_counts_by_split[split_name] = pd.read_csv(behavior_csv, index_col=0)
        print(f'[+] analyzed {split_name}')

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(os.path.join(output_root, 'summary_all_splits.csv'), index=False)

    if len(summary_df) > 1:
        records_plot = summary_df.set_index('split_name')[['train_records', 'val_records', 'test_records']]
        make_stacked_bar(
            records_plot,
            title='Record count by split file',
            ylabel='records',
            output_file=os.path.join(output_root, 'bar_records_stacked_all_splits.png'),
        )

        frames_plot = summary_df.set_index('split_name')[['train_frames', 'val_frames', 'test_frames']]
        make_stacked_bar(
            frames_plot,
            title='Frame count by split file',
            ylabel='frames',
            output_file=os.path.join(output_root, 'bar_frames_stacked_all_splits.png'),
        )

        ordered_splits = sorted(behavior_counts_by_split.keys(), key=_split_sort_key)
        for subset in ['train', 'val', 'test']:
            evolution_df = pd.DataFrame(
                {
                    split_name: behavior_counts_by_split[split_name][subset]
                    for split_name in ordered_splits
                }
            ).T
            evolution_df.index.name = 'split_name'
            make_behavior_evolution_plot(evolution_df, subset, output_root)

    print('\n[done] report generated at:')
    print(output_root)


if __name__ == '__main__':
    main()
