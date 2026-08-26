from typing import List, Dict, Set, Any
from src.config import ROLES, RESTRICTED_DOCUMENTS

def is_role_allowed(filename: str, role: str) -> bool:
    """
    Check if the given role is allowed to access the specified document.
    """
    if role not in ROLES:
        return False
    
    allowed_roles = RESTRICTED_DOCUMENTS.get(filename)
    if allowed_roles is None:
        # Not restricted, any valid role can access
        return True
    
    return role in allowed_roles

def filter_chunks_by_role(chunks: List[Dict[str, Any]], role: str) -> List[Dict[str, Any]]:
    """
    Filter the document chunks based on the user's role.
    Only returns chunks that the role is authorized to view.
    """
    return [chunk for chunk in chunks if is_role_allowed(chunk["file"], role)]
