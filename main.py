import torch
from torch.utils.data import DataLoader
import argparse

from config import device
from train import train_model
from visual import run_visual
from testloader import run_visualizer_checks  
from analyze_checkpoint import run_checkpoint_analyzer

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="запуск train / visual / check / analyze")
    parser.add_argument("--mode", type=str, default="train", 
                        choices=["train", "visual", "testloader", "analyze"],
                        help="режим работы")
    
    args = parser.parse_args()
    
    print(f"Using device: {device}")
    print(f"Running mode: {args.mode}")

    if args.mode == "train":
        train_model()
    elif args.mode == "visual":
        run_visual()
    elif args.mode == "testloader":
        run_visualizer_checks()
    elif args.mode == "analyze":
        run_checkpoint_analyzer()
    
    #print(f"Using device: {device}")
    #train_model()
    #run_visual()
    #run_visualizer_checks()
    #run_checkpoint_analyzer()
