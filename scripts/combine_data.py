#!/usr/bin/env python3
"""
combine_data.py

Finds response data for each subject to creates three combined files:

- Participants_practice_data.csv: All practice trials from familiarisation
- Participants_encoding_retrieval_data.csv: All pre-sleep encoding/retrieval trials
- Participants_post_sleep_data.csv: All post-sleep retrieval trials

"""

import csv
import argparse
from pathlib import Path


def find_subjects(data_dir):
    """Find all subject directories in BIDS format."""
    subjects = []
    for item in Path(data_dir).iterdir():
        if item.is_dir() and item.name.startswith('sub-'):
            subjects.append(item)
    return sorted(subjects)


def find_session_files(subject_dir, file_pattern):
    """Find all CSV files matching pattern in subject's session directories.
    """
    files = []
    for session_dir in sorted(subject_dir.iterdir()):
        if session_dir.is_dir() and session_dir.name.startswith('ses-'):
            beh_dir = session_dir / 'beh'
            if beh_dir.exists():
                for f in sorted(beh_dir.glob(file_pattern)):
                    files.append(f)
    return files


def extract_all_rows(csv_path):
    """Extract all rows from CSV file.
    
    Returns:
        tuple: (headers list, rows list of dicts)
    """
    headers = []
    rows = []
    
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames
        
        for row in reader:
            rows.append(row)
    
    return headers, rows


def combine_files(file_pattern, data_dir, output_path, file_type_name):
    """Combine all matching files into a single CSV file."""
    all_headers = []
    all_rows = []
    files_processed = []
    
    subjects = find_subjects(data_dir)
    
    if not subjects:
        print(f"Warning: No subjects found in {data_dir}")
        return
    
    for subject_dir in subjects:
        subject_id = subject_dir.name
        csv_files = find_session_files(subject_dir, file_pattern)
        
        for csv_file in csv_files:
            session = csv_file.parts[-3]  # ses-XX from path
            headers, rows = extract_all_rows(csv_file)
            
            if not rows:
                continue
            
            all_rows.extend(rows)
            
            for h in headers:
                if h not in all_headers:
                    all_headers.append(h)
            
            files_processed.append(csv_file.name)
            print(f"  {subject_id}/{session}: {csv_file.name} ({len(rows)} rows)")
    
    if not all_rows:
        print(f"Warning: No data found for {file_type_name}")
        return
    
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=all_headers, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(all_rows)
    
    print(f"\n{file_type_name}:")
    print(f"  Files: {len(files_processed)}")
    print(f"  Total rows: {len(all_rows)}")
    print(f"  Output: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Combine WI task participant data into single CSV files'
    )
    parser.add_argument(
        '--data-dir',
        default=None,
        help='Data directory (default: ../data relative to script)'
    )
    parser.add_argument(
        '--output-dir',
        default=None,
        help='Output directory (default: ../analysis/data_combined relative to script)'
    )
    
    args = parser.parse_args()
    
    script_dir = Path(__file__).parent.resolve()
    project_root = script_dir.parent
    
    data_dir = Path(args.data_dir) if args.data_dir else project_root / 'data'
    output_dir = Path(args.output_dir) if args.output_dir else project_root / 'analysis' / 'data_combined'
    
    print(f"Data directory: {data_dir}")
    print(f"Output directory: {output_dir}")
    print()
    
    print("=" * 60)
    print("Processing PRACTICE data (familiarisation)")
    print("=" * 60)
    combine_files(
        file_pattern='*_familiarisation.csv',
        data_dir=data_dir,
        output_path=output_dir / 'Participants_practice_data.csv',
        file_type_name='Practice Data'
    )
    
    print()
    print("=" * 60)
    print("Processing ENCODING/RETRIEVAL data (pre-sleep)")
    print("=" * 60)
    combine_files(
        file_pattern='*_encoding_retrieval.csv',
        data_dir=data_dir,
        output_path=output_dir / 'Participants_pre_sleep_data.csv',
        file_type_name='Encoding/Retrieval Data'
    )
    
    print()
    print("=" * 60)
    print("Processing POST-SLEEP RETRIEVAL data")
    print("=" * 60)
    combine_files(
        file_pattern='*_post-sleep_retrieval.csv',
        data_dir=data_dir,
        output_path=output_dir / 'Participants_post_sleep_data.csv',
        file_type_name='Post-Sleep Retrieval Data'
    )
    
    print()
    print("=" * 60)
    print("Done!")
    print("=" * 60)


if __name__ == '__main__':
    main()