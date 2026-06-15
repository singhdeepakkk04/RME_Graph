import time
import subprocess
import shutil
import os
from pathlib import Path

TARGET_DIR = Path(r"C:\Users\DeepakSamarBahadurSi\Downloads\Ragify")
RME_CMD_BASE = ["python", "-m", "rme_graph"]

def clean_target():
    print(f"Cleaning target directory {TARGET_DIR}...")
    rme_dir = TARGET_DIR / ".rme"
    if rme_dir.exists():
        shutil.rmtree(rme_dir)
    
    rme_html = TARGET_DIR / "graph_visualization.html"
    if rme_html.exists():
        rme_html.unlink()
        
    graphify_out = TARGET_DIR / "graphify-out"
    if graphify_out.exists():
        shutil.rmtree(graphify_out)

def run_cmd(cmd, cwd):
    start = time.perf_counter()
    subprocess.run(cmd, cwd=cwd, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return time.perf_counter() - start

def main():
    print("=== BENCHMARKING RME vs GRAPHIFY ===")
    
    # --- RME BENCHMARK ---
    clean_target()
    print("\n[RME Benchmark]")
    
    # 1. Init
    t_rme_init = run_cmd(RME_CMD_BASE + ["init"], cwd=TARGET_DIR)
    print(f"  RME Init:       {t_rme_init:.4f} seconds")
    
    # 2. Extract (AST only, no semantic)
    t_rme_extract = run_cmd(RME_CMD_BASE + ["index", "--no-semantic"], cwd=TARGET_DIR)
    print(f"  RME Extract:    {t_rme_extract:.4f} seconds")
    
    # 3. Visualize
    t_rme_viz = run_cmd(RME_CMD_BASE + ["visualize"], cwd=TARGET_DIR)
    print(f"  RME Visualize:  {t_rme_viz:.4f} seconds")
    
    total_rme = t_rme_init + t_rme_extract + t_rme_viz
    print(f"  RME Total:      {total_rme:.4f} seconds")


    # --- GRAPHIFY BENCHMARK ---
    clean_target()
    print("\n[Graphify Benchmark]")
    
    # Graphify doesn't have an init command, it generates on extract.
    # To do pure structural without LLM, graphify recommends `update` with force
    # Wait, graphify `extract` does LLM. `update` doesn't do LLM.
    # But graphify needs an initial graph to update.
    # Actually, running `graphify update .` will create the graph if it doesn't exist?
    # Let's just run `graphify update . --no-cluster`
    t_graphify_extract = run_cmd(["graphify", "update", ".", "--no-cluster"], cwd=TARGET_DIR)
    print(f"  Graphify Extract: {t_graphify_extract:.4f} seconds")
    
    # Visualize
    t_graphify_viz = run_cmd(["graphify", "tree"], cwd=TARGET_DIR)
    print(f"  Graphify Visualize: {t_graphify_viz:.4f} seconds")
    
    total_graphify = t_graphify_extract + t_graphify_viz
    print(f"  Graphify Total:     {total_graphify:.4f} seconds")
    
    print("\n=== SUMMARY ===")
    if total_rme < total_graphify:
        speedup = total_graphify / total_rme
        print(f"RME is {speedup:.1f}x FASTER than Graphify structurally!")
    else:
        speedup = total_rme / total_graphify
        print(f"Graphify is {speedup:.1f}x FASTER than RME structurally!")

if __name__ == "__main__":
    main()
