# Independent-Machine-learning-projects
Machine learning and deep learning specialization inspired projects
The data USED is the famous UCI Electricity consumption data that span from 2011 to 2015.

A quick assessment of the data authenticity was carried out. All substations with zero entries where erased
Next, stability between features was a priority especially since there are limited information/features in the database. Streamlining the quantity to most stable sets was necessary
We achieve 6 using both Pearson and Auto-correlation analysis.
The created 3 sets of sequences; both of features and corresponding targets
The first two were used to train and compare stateless RNN_LSTM. One with non overlapping and the other with overlapping sequences.
For this Project, I realized that the data_overlapping trained stateless RNN_LSTM out performs the non-overlapping with about 20 %.
The remaining set of sequence were used to train a stateful version of the RNN_LSTM and unfortunately, it was not convincing.


Based on the dataset used, its more realistic to develope a stateless RNN_LSTM for energy consumption
