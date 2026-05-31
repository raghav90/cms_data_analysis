import pandas as pd
import polars as pl
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing

# Configuration
mbsf_dir = '/chda/data/cms70675_patel/sas/outpatient_ma'
parquet_dir = '/chda/data/cms70675_patel/parquet/outpatient_ma'
Path(parquet_dir).mkdir(exist_ok=True)

def convert_sas_to_parquet(sas_file, parquet_file):
    """
    Convert large SAS file to Parquet in chunks to avoid memory issues
    """
    try:
        print(f"Converting {os.path.basename(sas_file)}...")
        
        # Read and convert
        pd_sas = pd.read_sas(sas_file)
        pd_sas.to_parquet(parquet_file, compression='zstd')
        
        file_size_gb = os.path.getsize(parquet_file) / (1024**3)
        print(f"Saved {os.path.basename(parquet_file)} ({file_size_gb:.2f}GB)")
        
        del pd_sas
        return True, parquet_file
    except Exception as e:
        print(f" Error converting {sas_file}: {e}")
        return False, sas_file

def main():
    # Get list of files to process
    file_names = [f for f in os.listdir(mbsf_dir) 
                  if f.endswith('.sas7bdat')]
    
    # Filter out already converted files
    files_to_convert = []
    for fname in file_names:
        fname_par = fname.split('.')[0] + '.parquet'
        parquet_path = os.path.join(parquet_dir, fname_par)
        if not os.path.exists(parquet_path):
            sas_path = os.path.join(mbsf_dir, fname)
            files_to_convert.append((sas_path, parquet_path))
    
    if not files_to_convert:
        print("All files already converted!")
        return
    
    print(f"Converting {len(files_to_convert)} files in parallel...\n")
    
    # Determine number of workers (be conservative with RAM)
    # Each file is ~10GB, so if you have 64GB RAM, use ~3-4 workers
    max_workers = max(1, multiprocessing.cpu_count() // 2)
    
    # Process files in parallel
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        # Submit all tasks
        futures = {
            executor.submit(convert_sas_to_parquet, sas_path, parquet_path): (sas_path, parquet_path)
            for sas_path, parquet_path in files_to_convert
        }
        
        # Track progress
        completed = 0
        for future in as_completed(futures):
            completed += 1
            success, result = future.result()
            sas_path, parquet_path = futures[future]
            
            if success:
                print(f"[{completed}/{len(files_to_convert)}] Completed")
            
            print()  # Spacing between files

if __name__ == '__main__':
    main()