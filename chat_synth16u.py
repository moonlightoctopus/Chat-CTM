"""The UNSEEN phrasings of chat_synth16 (not in its training world) - for testing replies to wordings it has not heard."""
import chat_synth16
def synth_pairs(): return chat_synth16.unseen_pairs(80)
