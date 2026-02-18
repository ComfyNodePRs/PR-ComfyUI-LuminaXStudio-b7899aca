from .lumina_node import LuminaXPromptsNode, LuminaXOFMNode

NODE_CLASS_MAPPINGS = {
    "LuminaXPromptsNode": LuminaXPromptsNode,
    "LuminaXOFMNode": LuminaXOFMNode
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LuminaXPromptsNode": "✨ Lumina X Prompts by AlienMH27",
    "LuminaXOFMNode": "👯 Lumina X OFMs by AlienMH27"
}

__all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS']