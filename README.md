# idk-digit-classifier
This system takes an 8×8 grayscale digit image and predicts a label from 0 to 7, answering "I don't know" when the input is far from the training data or the model's confidence is below 0.99. On the test set it answered 66% of known digits with 100% accuracy, and it rejected about 99% of unseen 8s and 9s and all tested random-noise, inverted and blank images. It has not been tested on real-world photos and should not be used for high-stakes decisions without human review.
# IDK Digit Classifier

## Overview

This system takes an 8×8 grayscale digit image and predicts a digit from 0 to 7. When the input is too far from the training data or the model's confidence falls below the configured threshold of 0.99, it abstains and returns **"I don't know"** instead of forcing a prediction.

On the held-out test set, the system correctly classified 100% of the known digits it chose to answer, while answering on 66% of known-digit samples. It rejected approximately 99% of unseen 8s and 9s, as well as all tested random-noise, inverted, and blank images.

The system has not been evaluated on real-world photographs and should not be used for high-stakes decisions without human review.
