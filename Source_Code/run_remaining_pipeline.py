import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_and_evaluate import train_and_evaluate
from run_xai_evaluation import run_xai
from comparative_analysis import run_comparative_analysis

for arch in ["densenet121", "xception"]:
    train_and_evaluate(arch=arch, batch_size=32, epochs_s1=3, epochs_s2=3)

run_xai()
run_comparative_analysis()
print("\nALL SELECTED MODELS (DENSENET121, XCEPTION), XAI, AND COMPARATIVE ANALYSIS COMPLETED!")
