# eeg_tools: EEG 分析工具包（移植自 EEGAgent-main/tools）
from .register import function_register
from .registerData import registerData, getRegisteredData
from . import preprocessing, polar, reflectData, windowInfo, healthMDD

__all__ = ['function_register', 'registerData', 'getRegisteredData']
