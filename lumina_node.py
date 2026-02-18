import os
import torch
import gc
import folder_paths # Required for dynamic paths

# Try to import llama_cpp, handle error if missing
try:
    from llama_cpp import Llama
    AI_AVAILABLE = True
except ImportError:
    AI_AVAILABLE = False

# --- REGISTER LLAMA MODEL PATH ---
# This tells ComfyUI to look for a folder named 'llama' inside the 'models' directory
folder_paths.folder_names_and_paths["llama"] = ([os.path.join(folder_paths.models_dir, "llama")], {".gguf"})

# ====================================================================================
#  USER CONFIGURATION: EDIT YOUR PERSONAS HERE
# ====================================================================================
PERSONA_LIBRARY = {
    "Navya": "Navya is a high-net-worth influencer with a thick, full-figured, hyper-feminine hourglass body. She has a sleek chin-length bob hairstyle and a confident, elite presence. Do not slim her curves.",
    "Custom": "A generic female model.", 
    "None": "" 
}

# ====================================================================================
#  MASTER LISTS
# ====================================================================================
OUTFIT_LIST = [
    "None",
    "Athleisure: Gym Shorts & Tank",
    "Athleisure: Yoga Pants & Sports Bra",
    "Business: Corporate Suit",
    "Business: Pencil Skirt & Blouse",
    "Business: Sharp Blazer",
    "Casual: Crop Top & Shorts",
    "Casual: Off-Shoulder Top & Jeans",
    "Casual: Streetwear",
    "Erotic: Crotchless / Open",
    "Erotic: Ripped / Torn Clothing",
    "Erotic: Transparent / See-Through",
    "Erotic: Wet / Oiled Look",
    "Formal: Backless Gown",
    "Formal: Evening Gown",
    "Formal: High-Slit Dress",
    "Formal: Plunging Neckline",
    "Kink: Bondage Gear / Cuffs",
    "Kink: Collar / Choker",
    "Kink: Fishnet Bodysuit",
    "Kink: Harness / Straps",
    "Kink: Latex Catsuit",
    "Kink: Leather Corset",
    "Kink: PVC / Vinyl Outfit",
    "Lingerie: Babydoll / Chemise",
    "Lingerie: Bra & Panty Set",
    "Lingerie: Corset / Bustier",
    "Lingerie: Garter Belt & Stockings",
    "Lingerie: Lace Set",
    "Lingerie: Sheer / Mesh",
    "Lingerie: Teddy / Bodysuit",
    "Lingerie: Thong / G-String",
    "Minimal: Body Jewelry / Chains",
    "Minimal: Gloves / Opera Length",
    "Minimal: Nude",
    "Minimal: Pasties / Nipple Covers",
    "Nightwear: Lace Nightgown",
    "Nightwear: Satin Slip / Negligee",
    "Nightwear: Silk Pajamas",
    "Nightwear: Silk Robe",
    "Partywear: Club Bodycon Dress",
    "Partywear: Cocktail Dress",
    "Partywear: Sequined Mini",
    "Roleplay: Bunny Suit",
    "Roleplay: Cheerleader",
    "Roleplay: Maid Outfit",
    "Roleplay: Nurse Uniform",
    "Roleplay: Police / Cop Uniform",
    "Roleplay: Schoolgirl Skirt",
    "Roleplay: Secretary Blouse/Skirt",
    "Seductive: Crop Top & Shorts",
    "Seductive: High Heels Only",
    "Seductive: Low-Cut Blouse",
    "Seductive: Mini Dress",
    "Swimwear: Bikini",
    "Swimwear: Micro Bikini",
    "Swimwear: Monokini / One-Piece",
    "Swimwear: String Bikini",
    "Swimwear: Wetlook Swimsuit",
    "Traditional: Lehenga",
    "Traditional: Saree",
    "Traditional: Sheer Saree",
    "Winter: Fur Coat",
    "Winter: Velvet Robe"
]

STYLE_OPTIONS = [
    "None",
    "After", "Ahegao", "Anal", "Anime", "Ass", "Bare", "Bite", "Blood", "Blow", 
    "Bond", "Boudoir", "Bulge", "Chain", "Chair", "Cinematic", "Cock", "Couch", 
    "Cowgirl", "Cream", "Cum", "Cyberpunk", "DP", "Doggy", "Dom", "Dramatic", 
    "Drip", "Eat", "Erotic", "Facial", "Fantasy", "Foot", "Gang", "Gothic", 
    "Hard", "Heels", "Horror", "Inside", "Kiss", "Lick", "Lingerie", "Milk", 
    "Minimalist", "Mission", "Monster", "Nipples", "Noir", "Nude", "Oil Painting", 
    "Oiled", "Orgasm", "Passion", "Peek", "Pet", "Photorealistic", "Pussy", 
    "Rainbow", "Retro", "Rim", "Sci-Fi", "Seductive", "Sensual", "Sixty", 
    "Spoon", "Spread", "Squirt", "Stand", "Steampunk", "Suck", "Surreal", 
    "Taste", "Tease", "Tent", "Threes", "Underwear", "Watercolor", "Wet", "Worship"
]

LOCATION_OPTIONS = [
    "None", 
    "Alien Planet", "Bathtub", "Beach", "Bedroom", "Candlelit Room", "Castle", 
    "City Street", "Desert", "Dungeon", "Forest", "Kitchen", "Lake", "Living Room", 
    "Luxury Hotel Bar", "Mountain", "Nightclub", "Office", "Rooftop", "Shower", 
    "Snowy Cabin", "Spaceship", "Temple", "Underwater", "Volcano"
]

# ====================================================================================


# --- NODE 1: Lumina X Prompts (Structured + CLIP) ---
class LuminaXPromptsNode:
    """
    Generates structured prompts and encodes them with CLIP internally.
    Features: Multi-Style, Custom Outfits, VRAM Unloading, Direct Conditioning Output.
    """
    def __init__(self):
        self.llm = None
        self.current_model_path = ""
        self.current_device = ""

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                # DYNAMIC MODEL LOADING (Fixes Hardcoded Path Issue)
                "model_name": (folder_paths.get_filename_list("llama"),), 
                "clip": ("CLIP",), 
                "device": (["GPU (Default)", "CPU (Save VRAM)"],),
                "unload_model": ("BOOLEAN", {"default": False, "label_on": "Yes (Unload after gen)", "label_off": "No (Keep loaded)"}),
                
                "lora_triggers": ("STRING", {"multiline": True, "default": "", "placeholder": "e.g. <lora:skin_v1:0.8>, trigger_word"}),
                
                "subject_keywords": ("STRING", {"multiline": True, "default": "9avya, a stunning, curvaceous Indian woman"}),
                
                # OUTFIT SECTION
                "outfit_category": (OUTFIT_LIST,),
                "outfit_custom": ("STRING", {"default": "", "placeholder": "Custom outfit (Overwrites dropdown)..."}),

                # LOCATION & STYLE
                "location_preset": (LOCATION_OPTIONS,),
                "location_custom": ("STRING", {"default": "", "placeholder": "Custom location..."}),
                
                # STYLE MIXER (3 Slots + Custom)
                "style_1": (STYLE_OPTIONS,),
                "style_2": (STYLE_OPTIONS,),
                "style_3": (STYLE_OPTIONS,),
                "style_custom": ("STRING", {"default": "", "placeholder": "Additional style details..."}),

                "detail_level": (["short", "medium", "detailed"],),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "STRING")
    RETURN_NAMES = ("conditioning", "text_output")
    FUNCTION = "generate_prompt"
    CATEGORY = "Lumina X Studio"

    def generate_prompt(self, model_name, clip, device, unload_model, lora_triggers, subject_keywords, outfit_category, outfit_custom, location_preset, location_custom, style_1, style_2, style_3, style_custom, detail_level, seed):
        if not AI_AVAILABLE: return ("Error: llama-cpp-python not installed.", "Error")
        
        # RESOLVE MODEL PATH
        model_path = folder_paths.get_full_path("llama", model_name)
        if not model_path: return ("Error: Model file not found in models/llama", "Error")

        # Logic to pick custom or preset location
        final_location = location_custom if location_custom.strip() else location_preset
        if final_location == "None": final_location = ""
        
        # Logic to mix styles
        styles = []
        if style_1 != "None": styles.append(style_1)
        if style_2 != "None": styles.append(style_2)
        if style_3 != "None": styles.append(style_3)
        if style_custom.strip(): styles.append(style_custom.strip())
        final_style = ", ".join(styles) if styles else "General"

        # Logic for Outfit (Custom takes priority)
        final_outfit = outfit_custom if outfit_custom.strip() else outfit_category
        if final_outfit == "None": final_outfit = "Appropriate for the scene"

        # Device Logic
        gpu_layers = -1 if device == "GPU (Default)" else 0

        # Load Model
        if self.llm is None or self.current_model_path != model_path or self.current_device != device:
            if not os.path.exists(model_path): return ("Error: Model not found.", "Error")
            print(f"Lumina X: Loading Model from {model_path} on {device}...")
            self.llm = Llama(model_path=model_path, n_gpu_layers=gpu_layers, n_ctx=4096, verbose=False)
            self.current_model_path = model_path
            self.current_device = device

        # Instructions
        if detail_level == "short":
            instr = "Provide concise descriptions (1-2 sentences) for EACH header. Do NOT skip any headers."
        elif detail_level == "medium":
            instr = "Provide moderate detail (3-4 sentences) for each header."
        else: # detailed
            instr = (
                "Provide EXTREMELY DETAILED, sensory-rich paragraphs for every single header. "
                "Write at least 3-4 full sentences per section. Describe texture, lighting, smell, and emotion. "
                "Do NOT summarize. Be expansive."
            )
        
        system_prompt = (
            "You are an elite Prompt Architect. "
            "CRITICAL RULE: You MUST fill out ALL of the following headers with rich detail. "
            "HEADERS TO USE:\n"
            "## Subject:\n## Action/Scene:\n## Outfits/Props:\n## Background:\n## Lighting/Style:\n## Overall Mood of the photo:\n## Enhancers:\n"
        )

        user_prompt = (
            f"Generate a structured prompt based on:\n"
            f"SUBJECT: {subject_keywords}\n"
            f"LOCATION: {final_location}\n"
            f"OUTFIT CONSTRAINT: {final_outfit} (Ensure this outfit is strictly adhered to and fits the location context intelligently.)\n"
            f"STYLE MIX: {final_style}\n"
            f"INSTRUCTION: {instr}\n"
            "Ensure you complete every single section listed above."
        )

        try:
            output = self.llm.create_chat_completion(
                messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
                max_tokens=4096,
                temperature=0.7
            )
            generated_text = output['choices'][0]['message']['content']
            
            if lora_triggers.strip():
                final_text = f"{lora_triggers}\n\n{generated_text}"
            else:
                final_text = generated_text

            # CLIP ENCODING
            tokens = clip.tokenize(final_text)
            cond, pooled = clip.encode_from_tokens(tokens, return_pooled=True)
            
            # VRAM Cleanup
            if unload_model:
                del self.llm
                self.llm = None
                self.current_model_path = ""
                self.current_device = ""
                gc.collect()
                torch.cuda.empty_cache()
                
            return ([[cond, {"pooled_output": pooled}]], final_text)
            
        except Exception as e:
            return (None, f"Error: {e}")


# --- NODE 2: Lumina X OFMs (Persona Mixer + CLIP) ---
class LuminaXOFMNode:
    """
    Specialized node for Influencer Management (Navya).
    Features: Direct CLIP Encoding, Outfit Logic, Persona Mixing.
    """
    def __init__(self):
        self.llm = None
        self.current_model_path = ""
        self.current_device = ""

    @classmethod
    def INPUT_TYPES(s):
        persona_list = list(PERSONA_LIBRARY.keys())
        time_options = ["Golden Hour", "Mid-Day Sun", "Blue Hour", "Night (Flash)", "Night (Ambient)", "Morning Haze"]
        camera_options = ["Third-Person Candid", "Smartphone Mirror Selfie", "Eye-Level Portrait", "Low Angle", "Over-the-Shoulder"]
        
        return {
            "required": {
                # DYNAMIC MODEL LOADING
                "model_name": (folder_paths.get_filename_list("llama"),), 
                "clip": ("CLIP",),
                "device": (["GPU (Default)", "CPU (Save VRAM)"],),
                "unload_model": ("BOOLEAN", {"default": False, "label_on": "Yes (Unload after gen)", "label_off": "No (Keep loaded)"}),
                
                "primary_model": (persona_list, {"default": "Navya"}),
                "secondary_model": (persona_list, {"default": "None"}),
                
                "action_scene": ("STRING", {"multiline": True, "default": "Taking a selfie", "placeholder": "Action..."}),
                
                # OUTFIT SELECTOR
                "outfit_category": (OUTFIT_LIST,),
                "outfit_details": ("STRING", {"multiline": True, "default": "", "placeholder": "Custom outfit details (Overrides dropdown)..."}),
                
                "location": ("STRING", {"multiline": False, "default": "Nightclub", "placeholder": "Location..."}),
                
                "time_of_day": (time_options,),
                "camera_framing": (camera_options,),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "STRING")
    RETURN_NAMES = ("conditioning", "text_output")
    FUNCTION = "generate_ofm_prompt"
    CATEGORY = "Lumina X Studio"

    def generate_ofm_prompt(self, model_name, clip, device, unload_model, primary_model, secondary_model, action_scene, outfit_category, outfit_details, location, time_of_day, camera_framing, seed):
        if not AI_AVAILABLE: return ("Error: llama-cpp-python not installed.", "Error")

        # RESOLVE MODEL PATH
        model_path = folder_paths.get_full_path("llama", model_name)
        if not model_path: return ("Error: Model file not found in models/llama", "Error")

        # Logic for Outfit
        final_outfit = outfit_details if outfit_details.strip() else outfit_category
        if final_outfit == "None": final_outfit = "Fashionable influencer style appropriate for location"

        # Device Logic
        gpu_layers = -1 if device == "GPU (Default)" else 0

        # Load Model
        if self.llm is None or self.current_model_path != model_path or self.current_device != device:
            if not os.path.exists(model_path): return ("Error: Model not found.", "Error")
            print(f"Lumina X OFM: Loading Model from {model_path} on {device}...")
            self.llm = Llama(model_path=model_path, n_gpu_layers=gpu_layers, n_ctx=4096, verbose=False)
            self.current_model_path = model_path
            self.current_device = device

        # Construct Cast
        desc_1 = PERSONA_LIBRARY.get(primary_model, "")
        desc_2 = PERSONA_LIBRARY.get(secondary_model, "")
        
        if secondary_model == "None" or secondary_model == primary_model:
            subject_block = f"Subject: {primary_model}. Description: {desc_1}"
            role_prompt = f"Generate a photo of {primary_model}."
        else:
            subject_block = f"Subject 1: {primary_model} ({desc_1})\nSubject 2: {secondary_model} ({desc_2})"
            role_prompt = f"Generate a photo of {primary_model} and {secondary_model} together."

        # System Prompt
        system_prompt = (
            "ROLE: You are an elite AI Prompt Architect for 'Lumina X OFM'.\n"
            "RULES: STRICTLY adhere to the body types provided. Style: Candid, unposed, social media realism.\n"
            "OUTFIT LOGIC: Use the provided outfit constraint. Ensure it makes sense for the location.\n"
            "OUTPUT FORMAT: A single, highly detailed prompt paragraph."
        )

        user_prompt = (
            f"{role_prompt}\nCHARACTERS:\n{subject_block}\nACTION: {action_scene}\n"
            f"OUTFIT CONSTRAINT: {final_outfit}\nLOCATION: {location}\nLIGHTING: {time_of_day}\nCAMERA: {camera_framing}\n"
            "Write the prompt now."
        )

        try:
            output = self.llm.create_chat_completion(
                messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
                max_tokens=4096,
                temperature=0.7
            )
            final_text = output['choices'][0]['message']['content']

            # CLIP ENCODING
            tokens = clip.tokenize(final_text)
            cond, pooled = clip.encode_from_tokens(tokens, return_pooled=True)

            if unload_model:
                del self.llm
                self.llm = None
                self.current_model_path = ""
                self.current_device = ""
                gc.collect()
                torch.cuda.empty_cache()
                
            return ([[cond, {"pooled_output": pooled}]], final_text)
            
        except Exception as e:
            return (None, f"Error: {e}")