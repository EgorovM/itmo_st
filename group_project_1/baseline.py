# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load

import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)

# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    print(dirname)

# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All" 
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session

import random
import librosa


random.seed(23)


class Submission(object):
    def __init__(self):
        self.root_path = '/kaggle/input/competitions/asr-2026-spoken-numbers-recognition-challenge'
        self.test_df = pd.read_csv(f'{self.root_path}/test.csv')
        self.save_path = '/kaggle/working'

    def score_file(self, filepath: str = None):
        audio_samples, _ = librosa.load(filepath, sr=16_000)  # make sure you trained model for 16 kHz input, otherwise do resampling here

        # <PLACEHOLDER>
        # Do your NN inference and decoding for audio_samples here

        # I use random number for a submission
        transcription = random.randint(1_000, 999_999)
        assert type(transcription) == int
        return transcription
    
    def prepare_submission(self):
        self.test_df['transcription'] = self.test_df['filename'].apply(
            lambda x: self.score_file(f'{self.root_path}/{x}')
        )

    def save_submission(self, path: str =None):
        if not path:
            path = f'{self.save_path}/submission.csv'
        self.test_df[['filename', 'transcription']].to_csv(path, index=False)

# create submission
submission = Submission()

# score each file with random value
submission.prepare_submission()

submission.test_df.head()

# save results to csv for submission
submission.save_submission()