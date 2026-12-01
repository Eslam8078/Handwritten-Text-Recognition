import os
import cvlite
import numpy as np
from symspellpy import SymSpell
import symspellpy
from model.preprocessor import TextImagePreprocessor
from np_engine import NumpyHTR

BASE = os.path.dirname(os.path.abspath(__file__))
CHAR_LIST = os.path.join(BASE, 'model', 'charList.txt')
WEIGHTS = os.path.join(BASE, 'model', 'weights.npz')

_MODEL = None
_SYM = None


def preprocess_image(file):
    img_array = np.frombuffer(file.read(), np.uint8)
    image = cvlite.imdecode_gray(img_array)
    preprocessor = TextImagePreprocessor(target_image_size=(256, 32), dynamic_width=True, padding=16)
    return preprocessor.process_image(image)


def char_list_from_file():
    with open(CHAR_LIST) as f:
        return list(f.read())


def infer_image(img):
    global _MODEL, _SYM
    if _MODEL is None:
        _MODEL = NumpyHTR(WEIGHTS, char_list_from_file())
    recognized_text, probability = _MODEL.infer(img)
    recognized = [recognized_text]
    text = " ".join(recognized)

    if _SYM is None:
        _SYM = SymSpell(max_dictionary_edit_distance=3, prefix_length=7)
        dictionary_path = os.path.join(os.path.dirname(symspellpy.__file__), "frequency_dictionary_en_82_765.txt")
        _SYM.load_dictionary(dictionary_path, term_index=0, count_index=1)
    suggestions = _SYM.lookup_compound(text, max_edit_distance=3)
    corrected = ""
    for suggestion in suggestions:
        corrected += str(suggestion)
    split_text = corrected.split(",", 1)
    return recognized, str(probability), split_text[0]
