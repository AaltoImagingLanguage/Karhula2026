from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import seaborn as sns
import pandas as pd
import scipy.stats

plt.style.use('seaborn-v0_8-colorblind')
sns.color_palette("colorblind")
cmap = ListedColormap(sns.color_palette('colorblind'))
cmap_colours = cmap.colors

# Load both PLV and power spectral accuracies
df_lown = pd.read_csv("../../../../accuracies/plv_gamma_lown_bootstrap.csv")
df_lown2 = pd.read_csv("../../../../accuracies/spectra_lown_bootstrap.csv")

# Collect information from accuracy matrices and create a joint dataframe for plotting
Ns = df_lown['N'].tolist()
Trains = df_lown['Train_acc_inverse'].tolist()
Tests = df_lown['Test_acc_inverse'].tolist()
Ps = df_lown['Test_inv_p'].tolist()

df_joint = pd.DataFrame(columns=['Metric', 'N', 'Set', 'Accuracy', 'p'])

for i in range(0, 20):
    row = pd.DataFrame([{'Metric': 'PLV', 'N': Ns[i], 'Set': 'Train', 'Accuracy': Trains[i], 'p': Ps[i]}])
    df_joint = pd.concat([df_joint, row], ignore_index=True)
    row = pd.DataFrame([{'Metric': 'PLV', 'N': Ns[i], 'Set': 'Test', 'Accuracy': Tests[i], 'p': Ps[i]}])
    df_joint = pd.concat([df_joint, row], ignore_index=True)
    
Ns = df_lown2['N'].tolist()
Trains = df_lown2['Train_acc_inverse'].tolist()
Tests = df_lown2['Test_acc_inverse'].tolist()
Ps = df_lown2['Test_inv_p'].tolist()

for i in range(0, 20):
    row = pd.DataFrame([{'Metric': 'Spectra', 'N': Ns[i], 'Set': 'Train', 'Accuracy': Trains[i], 'p': Ps[i]}])
    df_joint = pd.concat([df_joint, row], ignore_index=True)
    row = pd.DataFrame([{'Metric': 'Spectra', 'N': Ns[i], 'Set': 'Test', 'Accuracy': Tests[i], 'p': Ps[i]}])
    df_joint = pd.concat([df_joint, row], ignore_index=True)

# Plot accuracies as function of training sample size    
sns.relplot(df_joint, x='N', y='Accuracy', hue='Metric', kind='line', estimator='mean', errorbar='se', style='Set', palette=[cmap_colours[5], cmap_colours[6]])
plt.savefig("../../../../plots/lown_plv_spectra_joint.pdf", format='pdf')
plt.close()

# Compute multiple comparisons correction and save the DataFrame
df_joint['Test_inv_p'] = scipy.stats.false_discovery_control(df_joint['Test_inv_p'], method='bh')
df_joint.to_csv("../../../../accuracies/low_n_accuracies_all_fdr_corr.csv")

# Print mean accuracies and SEM
for metr in ['PLV', 'Spectra']:
    temp = df_joint[df_joint['Metric'] == metr]
    for n in [20,25,30,35,44]:
        temp2 = temp[temp['N'] == n]
        temp_train = temp2[temp2['Set'] == 'Train']
        temp_test = temp2[temp2['Set'] == 'Test']
        print(f"For {metr} and N={n} training accuracy (SEM): {np.mean(temp_train['Accuracy'])} ({np.std(temp_train['Accuracy'])/np.sqrt(4)}), test accuracy (SEM): {np.mean(temp_test['Accuracy'])} ({np.std(temp_test['Accuracy'])/np.sqrt(4)}), and max corrected p-value: {np.max(temp_test['p'])}")
