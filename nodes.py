import torch
import os
import folder_paths
from safetensors.torch import save_file, load_file

class SaveWanVideoLatent:
    """
    Saves Wan video latents to output directory with support for subfolders.
    Saves the complete latent dictionary including samples and any metadata.
    """
    def __init__(self):
        self.output_dir = folder_paths.get_output_directory()
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("LATENT", {"tooltip": "Wan video latent tensor"}),
                "filename": ("STRING", {"default": "wan_latent", "tooltip": "Filename without extension"}),
            },
            "optional": {
                "subdirectory": ("STRING", {"default": "", "tooltip": "Subfolder in output/ (created if needed)"}),
            }
        }
    
    RETURN_TYPES = ()
    FUNCTION = "save_latent"
    OUTPUT_NODE = True
    CATEGORY = "WanVideo/latent"
    DESCRIPTION = "Save Wan video latents to output folder with optional subdirectories"

    def save_latent(self, latent, filename, subdirectory=""):
        # Build save path
        save_dir = self.output_dir
        if subdirectory:
            # Security: prevent directory traversal
            subdirectory = os.path.normpath(subdirectory).replace("..", "_")
            save_dir = os.path.join(save_dir, subdirectory)
            os.makedirs(save_dir, exist_ok=True)
        
        # Handle filename conflicts
        base_path = os.path.join(save_dir, filename)
        full_path = f"{base_path}"
        
        counter = 1
        while os.path.exists(full_path):
            full_path = f"{base_path}_{counter:03d}.safetensors"
            counter += 1
        
        try:
            # Convert latent dict to safetensors format
            # Safetensors only stores tensors, so we store non-tensor metadata as strings
            tensors = {}
            metadata = {}
            
            for key, value in latent.items():
                if isinstance(value, torch.Tensor):
                    tensors[key] = value
                else:
                    metadata[key] = str(value)
            
            save_file(tensors, full_path, metadata=metadata)
            
            print(f"[WanVideo LatentIO] Saved to: {full_path}")
            return {}
            
        except Exception as e:
            print(f"[WanVideo LatentIO] Error saving: {e}")
            raise

class LoadWanVideoLatent:
    """
    Loads Wan video latents from either input or output directories.
    Supports subdirectories for organized latent storage.
    """
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "filename": ("STRING", {"default": "", "tooltip": "Filename with extension (e.g., latent.safetensors)"}),
                "source_directory": (["input", "output"], {"default": "input", "tooltip": "Load from ComfyUI/input or ComfyUI/output"}),
            },
            "optional": {
                "subdirectory": ("STRING", {"default": "", "tooltip": "Subfolder within selected directory"}),
            }
        }
    
    RETURN_TYPES = ("LATENT",)
    FUNCTION = "load_latent"
    CATEGORY = "WanVideo/latent"
    DESCRIPTION = "Load Wan video latents from input or output folders"

    def load_latent(self, filename, source_directory="output", subdirectory=""):
        # Determine base directory
        if source_directory == "input":
            base_dir = folder_paths.get_input_directory()
        else:
            base_dir = folder_paths.get_output_directory()
        
        # Build full path
        if subdirectory:
            subdirectory = os.path.normpath(subdirectory).replace("..", "_")
            base_dir = os.path.join(base_dir, subdirectory)
        
        full_path = os.path.join(base_dir, filename)
        
        # Try to find file with auto-extension
        if not os.path.exists(full_path):
            for ext in [".safetensors", ".pt", ".pth"]:
                test_path = full_path + ext
                if os.path.exists(test_path):
                    full_path = test_path
                    break
        
        if not os.path.exists(full_path):
            raise FileNotFoundError(f"[WanVideo LatentIO] File not found: {full_path}")
        
        try:
            if full_path.endswith(".safetensors"):
                # Load safetensors
                tensors = load_file(full_path)
                # Try to reconstruct metadata if present
                # Note: safetensors metadata loading requires additional handling
                latent = dict(tensors)
                
                # Ensure samples key exists
                if "samples" not in latent and len(latent) > 0:
                    # If only one tensor, assume it's samples
                    if len(latent) == 1:
                        latent = {"samples": list(latent.values())[0]}
            else:
                # Load PyTorch file
                latent = torch.load(full_path, map_location="cpu")
                if not isinstance(latent, dict):
                    latent = {"samples": latent}
            
            print(f"[WanVideo LatentIO] Loaded from: {full_path}")
            return (latent,)
            
        except Exception as e:
            print(f"[WanVideo LatentIO] Error loading: {e}")
            raise

NODE_CLASS_MAPPINGS = {
    "SaveWanVideoLatent": SaveWanVideoLatent,
    "LoadWanVideoLatent": LoadWanVideoLatent,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SaveWanVideoLatent": "Save Wan Video Latent",
    "LoadWanVideoLatent": "Load Wan Video Latent",
}