from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import seaborn as sns

plt.style.use('seaborn-v0_8-colorblind')
cmap = ListedColormap(sns.color_palette('colorblind'))
cmap_colours = cmap.colors

data_type = 0  # 0: connectivity, 1: spectra

fc_metrics = ['plv', 'iplv', 'plm', 'aec']

acc_type = 0   # 0: within-condition accuracies, 1: between-condition accuracies
acc_types = ['Within-condition', 'Between-condition']

if data_type == 0: 
    if acc_type == 0:
        for fc_metric in fc_metrics:
            for meas_cond in meas_conds:    
                if fc_metric != 'plv' and meas_cond != 'rest':
                    continue
                accs = np.loadtxt(f"../../../../accuracies/{meas_cond}_{fc_metric}_acc.csv", delimiter=',')
                
                #Training accuracy
                fig, ax = plt.subplots()
        
                freqs = ['Delta', 'Theta', 'Alpha', 'Beta low', 'Beta high', 'Gamma']
                accuracies = [np.mean(accs[0, 0:5]), np.mean(accs[1, 0:5]), np.mean(accs[2, 0:5]), np.mean(accs[3, 0:5]), np.mean(accs[4, 0:5]), np.mean(accs[5, 0:5])]
                sems = [np.std(accs[0, 0:5]) / np.sqrt(5), np.std(accs[1, 0:5]) / np.sqrt(5), np.std(accs[2, 0:5]) / np.sqrt(5), np.std(accs[3, 0:5]) / np.sqrt(5), np.std(accs[4, 0:5]) / np.sqrt(5), np.std(accs[5, 0:5]) / np.sqrt(5)]
                
                print(f'{acc_types[acc_type]} train accuracies and SEMs for {fc_metric} and {meas_cond}: ')
                print(accuracies)
                print(sems)
                
                bar_labels = ['Delta', 'Theta', 'Alpha', 'Beta low', 'Beta high', 'Gamma']
                bar_colors = [cmap_colours[0], cmap_colours[1], cmap_colours[2], cmap_colours[3], cmap_colours[4], cmap_colours[5]]
                
                ax.bar(freqs, accuracies, label=bar_labels, color=bar_colors, edgecolor='black')
                ax.errorbar(freqs, accuracies, yerr=sems, ecolor='black', elinewidth=0.8, ls='none')
                ax.set_ylabel('Identification accuracy')
                
                box = ax.get_position()
                ax.set_position([box.x0, box.y0, box.width * 0.8, box.height])
                ax.set_xticks(range(len(bar_labels)), labels = ['','','','','',''], rotation=45, ha='right', rotation_mode='anchor')
                ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1])
                ax.set_ylim(0,1.05)
                ax.legend(title='Frequency band', loc='center left', bbox_to_anchor=(1, 0.5))
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                
                plt.savefig(f"../../../../plots/brrr_trainacc_{fc_metric}_{meas_cond}.pdf", format='pdf')
                plt.close()
                
                # Test accuracy
                fig, ax = plt.subplots()
        
                freqs = ['Delta', 'Theta', 'Alpha', 'Beta low', 'Beta high', 'Gamma']
                accuracies = [np.mean(accs[0, 5:10]), np.mean(accs[1, 5:10]), np.mean(accs[2, 5:10]), np.mean(accs[3, 5:10]), np.mean(accs[4, 5:10]), np.mean(accs[5, 5:10])]
                sems = [np.std(accs[0, 5:10]) / np.sqrt(5), np.std(accs[1, 5:10]) / np.sqrt(5), np.std(accs[2, 5:10]) / np.sqrt(5), np.std(accs[3, 5:10]) / np.sqrt(5), np.std(accs[4, 5:10]) / np.sqrt(5), np.std(accs[5, 5:10]) / np.sqrt(5)]
                
                print(f'{acc_types[acc_type]} test accuracies and SEMs for {fc_metric} and {meas_cond}: ')
                print(accuracies)
                print(sems)
                
                bar_labels = ['Delta', 'Theta', 'Alpha', 'Beta low', 'Beta high', 'Gamma']
                bar_colors = [cmap_colours[0], cmap_colours[1], cmap_colours[2], cmap_colours[3], cmap_colours[4], cmap_colours[5]]
                
                ax.bar(freqs, accuracies, label=bar_labels, color=bar_colors, edgecolor='black')
                ax.errorbar(freqs, accuracies, yerr=sems, ecolor='black', elinewidth=0.8, ls='none')
                ax.set_ylabel('Identification accuracy')
                
                box = ax.get_position()
                ax.set_position([box.x0, box.y0, box.width * 0.8, box.height])
                ax.set_xticks(range(len(bar_labels)), labels = ['','','','','',''], rotation=45, ha='right', rotation_mode='anchor')
                ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1])
                ax.set_ylim(0,1.05)
                ax.legend(title='Frequency band', loc='center left', bbox_to_anchor=(1, 0.5))
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                
                plt.savefig(f"../../../../plots/brrr_testacc_{fc_metric}_{meas_cond}.pdf", format='pdf')
                plt.close()
        
    elif acc_type == 1:
        fc_metric = 'plv'
        for meas_cond in meas_conds:
            accs = np.loadtxt(f"../../../../accuracies/{meas_cond}_{fc_metric}_crossacc.csv", delimiter=',')
            
            #Training accuracy
            fig, axs = plt.subplots(1,4)
    
            freqs = ['Delta', 'Theta', 'Alpha', 'Beta low', 'Beta high', 'Gamma']
            bar_labels = ['Delta', 'Theta', 'Alpha', 'Beta low', 'Beta high', 'Gamma']
            bar_colors = [cmap_colours[0], cmap_colours[1], cmap_colours[2], cmap_colours[3], cmap_colours[4], cmap_colours[5]]
            
            inds = np.array([0, 4, 8, 12, 16, 20])
            conds = ['RS', 'WM', 'Story', 'Math']
            
            for axind, ax in enumerate(axs.flat): 
                accuracies = [np.mean(accs[inds[0], 0:5]), np.mean(accs[inds[1], 0:5]), np.mean(accs[inds[2], 0:5]), np.mean(accs[inds[3], 0:5]), np.mean(accs[inds[4], 0:5]), np.mean(accs[inds[5], 0:5])]
                sems = [np.std(accs[inds[0], 0:5]) / np.sqrt(5), np.std(accs[inds[1], 0:5]) / np.sqrt(5), np.std(accs[inds[2], 0:5]) / np.sqrt(5), np.std(accs[inds[3], 0:5]) / np.sqrt(5), np.std(accs[inds[4], 0:5]) / np.sqrt(5), np.std(accs[inds[5], 0:5]) / np.sqrt(5)]
                
                print(f'{acc_types[acc_type]} train accuracies and SEMs for {fc_metric} and {meas_cond}: ')
                print(accuracies)
                print(sems)
                
                ax.bar(freqs, accuracies, label=bar_labels, color=bar_colors, edgecolor='black')
                ax.errorbar(freqs, accuracies, yerr=sems, ecolor='black', elinewidth=0.8, ls='none')
                if axind == 0:
                    ax.set_ylabel('Identification accuracy')
                    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1])
                    ax.set_ylim(0,1.05)
                    ax.set_xticks(range(len(bar_labels)), labels = ['','','','','',''])
                    ax.spines['top'].set_visible(False)
                    ax.spines['right'].set_visible(False)
                elif axind == 1 or axind == 2:
                    ax.set_xticks(range(len(bar_labels)), labels = ['','','','','',''])
                    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1], labels = ['','','','','',''])
                    ax.set_ylim(0,1.05)
                    ax.spines['top'].set_visible(False)
                    ax.spines['right'].set_visible(False)
                    ax.spines['left'].set_visible(False)
                    ax.tick_params(axis="y", length=0)
                if axind == 3:
                    ax.set_xticks(range(len(bar_labels)), labels = ['','','','','',''])
                    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1], labels = ['','','','','',''])
                    ax.set_ylim(0,1.05)
                    ax.spines['top'].set_visible(False)
                    ax.spines['right'].set_visible(False)
                    ax.spines['left'].set_visible(False)
                    ax.tick_params(axis="y", length=0)
                ax.set_xlabel(conds[axind])
                inds = inds + 1
            
            plt.savefig(f"../../../../plots/brrrcross_trainacc_{fc_metric}_{meas_cond}.pdf", format='pdf')
            plt.close()
            
            # Test accuracy
            fig, axs = plt.subplots(1,4)
            
            freqs = ['Delta', 'Theta', 'Alpha', 'Beta low', 'Beta high', 'Gamma']
            bar_labels = ['Delta', 'Theta', 'Alpha', 'Beta low', 'Beta high', 'Gamma']
            bar_colors = [cmap_colours[0], cmap_colours[1], cmap_colours[2], cmap_colours[3], cmap_colours[4], cmap_colours[5]]
            
            inds = np.array([0, 4, 8, 12, 16, 20])
            conds = ['RS', 'WM', 'Story', 'Math']
            
            for axind, ax in enumerate(axs.flat): 
                accuracies = [np.mean(accs[inds[0], 5:10]), np.mean(accs[inds[1], 5:10]), np.mean(accs[inds[2], 5:10]), np.mean(accs[inds[3], 5:10]), np.mean(accs[inds[4], 5:10]), np.mean(accs[inds[5], 5:10])]
                sems = [np.std(accs[inds[0], 5:10]) / np.sqrt(5), np.std(accs[inds[1], 5:10]) / np.sqrt(5), np.std(accs[inds[2], 5:10]) / np.sqrt(5), np.std(accs[inds[3], 5:10]) / np.sqrt(5), np.std(accs[inds[4], 5:10]) / np.sqrt(5), np.std(accs[inds[5], 5:10]) / np.sqrt(5)]
                
                print(f'{acc_types[acc_type]} test accuracies and SEMs for {fc_metric} and {meas_cond}: ')
                print(accuracies)
                print(sems)
                
                ax.bar(freqs, accuracies, label=bar_labels, color=bar_colors, edgecolor='black')
                ax.errorbar(freqs, accuracies, yerr=sems, ecolor='black', elinewidth=0.8, ls='none')
                if axind == 0:
                    ax.set_ylabel('Identification accuracy')
                    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1])
                    ax.set_ylim(0,1.05)
                    ax.set_xticks(range(len(bar_labels)), labels = ['','','','','',''])
                    ax.spines['top'].set_visible(False)
                    ax.spines['right'].set_visible(False)
                elif axind == 1 or axind == 2:
                    ax.set_xticks(range(len(bar_labels)), labels = ['','','','','',''])
                    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1], labels = ['','','','','',''])
                    ax.set_ylim(0,1.05)
                    ax.spines['top'].set_visible(False)
                    ax.spines['right'].set_visible(False)
                    ax.spines['left'].set_visible(False)
                    ax.tick_params(axis="y", length=0)
                if axind == 3:
                    ax.set_xticks(range(len(bar_labels)), labels = ['','','','','',''])
                    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1], labels = ['','','','','',''])
                    ax.set_ylim(0,1.05)
                    ax.spines['top'].set_visible(False)
                    ax.spines['right'].set_visible(False)
                    ax.spines['left'].set_visible(False)
                    ax.tick_params(axis="y", length=0)
                ax.set_xlabel(conds[axind])
                inds = inds + 1
                
            plt.savefig(f"../../../../plots/brrrcross_testacc_{fc_metric}_{meas_cond}.pdf", format='pdf')
            plt.close()
        
else:    
    elif acc_type == 0:
        for meas_cond in meas_conds:
            accs = np.loadtxt(f"../../../../accuracies/{meas_cond}_spectra_acc.csv", delimiter=',').reshape(1,10)
            
            #Training accuracy
            fig, ax = plt.subplots()
    
            freqs = ['Spectra']
            accuracies = [np.mean(accs[0, 0:5])]
            sems = [np.std(accs[0, 0:5]) / np.sqrt(5)]
            
            print(f'{acc_types[acc_type]} train accuracies and SEMs for spectra and {meas_cond}: ')
            print(accuracies)
            print(sems)
            
            bar_labels = ['Spectra']
            bar_colors = [cmap_colours[6]]
            
            ax.bar(freqs, accuracies, label=bar_labels, color=bar_colors, edgecolor='black')
            ax.errorbar(freqs, accuracies, yerr=sems, ecolor='black', elinewidth=0.8)
            ax.set_ylabel('Identification accuracy')
            
            box = ax.get_position()
            ax.set_position([box.x0, box.y0, box.width * 0.2, box.height])
            ax.set_xticks(range(len(bar_labels)), labels = [''])
            ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1])
            ax.set_ylim(0,1.05)
            ax.legend(title='', loc='center left', bbox_to_anchor=(1, 0.5))
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            
            plt.savefig(f"../../../../plots/brrr_trainacc_spectra_{meas_cond}.pdf", format='pdf')
            plt.close()
            
            # Test accuracy
            fig, ax = plt.subplots()
    
            freqs = ['Spectra']
            accuracies = [np.mean(accs[0, 5:10])]
            sems = [np.std(accs[0, 5:10]) / np.sqrt(5)]
            
            print(f'{acc_types[acc_type]} test accuracies and SEMs for spectra and {meas_cond}: ')
            print(accuracies)
            print(sems)
            
            bar_labels = ['Spectra']
            bar_colors = [cmap_colours[6]]
            
            ax.bar(freqs, accuracies, label=bar_labels, color=bar_colors, edgecolor='black')
            ax.errorbar(freqs, accuracies, yerr=sems, ecolor='black', elinewidth=0.8)
            ax.set_ylabel('Identification accuracy')
            
            box = ax.get_position()
            ax.set_position([box.x0, box.y0, box.width * 0.2, box.height])
            ax.set_xticks(range(len(bar_labels)), labels = [''])
            ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1])
            ax.set_ylim(0,1.05)
            ax.legend(title='', loc='center left', bbox_to_anchor=(1, 0.5))
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            
            plt.savefig(f"../../../../plots/brrr_testacc_spectra_{meas_cond}.pdf", format='pdf')
            plt.close()
        
    elif acc_type ==1:
        for meas_cond in meas_conds:
            accs = np.loadtxt(f"../../../../accuracies/{meas_cond}_spectra_crossacc.csv", delimiter=',')
            
            #Training accuracy
            fig, ax = plt.subplots()
    
            freqs = ['RS', 'WM', 'Story', 'Math']
            bar_labels = ['Spectra','Spectra','Spectra','Spectra']
            bar_colors = [cmap_colours[6],cmap_colours[6],cmap_colours[6],cmap_colours[6]]
            
            conds = ['RS', 'WM', 'Story', 'Math']
            
            accuracies = []
            sems = []
            
            #for axind, ax in enumerate(axs.flat): 
            for axind in range(0,4):
                temp_acc = np.mean(accs[axind, 0:5])
                temp_sem = np.std(accs[axind, 0:5]) / np.sqrt(5)
                
                accuracies.append(temp_acc)
                sems.append(temp_sem)  # added this
                
                print(f'{acc_types[acc_type]} train accuracies and SEMs for spectra and {meas_cond}: ')
                print(temp_acc)
                print(temp_sem)
                
            ax.bar(freqs, accuracies, label=bar_labels, color=bar_colors, edgecolor='black', width=0.4)
            ax.errorbar(freqs, accuracies, yerr=sems, ecolor='black', elinewidth=0.8, ls='none')   # added this
            ax.set_ylabel('Identification accuracy')
            ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1])
            ax.set_ylim(0,1.05)
            ax.set_xticks(range(len(bar_labels)), labels = ['','','',''])
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            
            plt.savefig(f"../../../../plots/brrrcross_trainacc_spectra_{meas_cond}.pdf", format='pdf')
            plt.close()
            
            # Test accuracy
            fig, ax = plt.subplots()
    
            freqs = ['RS', 'WM', 'Story', 'Math']
            bar_labels = ['Spectra','Spectra','Spectra','Spectra']
            bar_colors = [cmap_colours[6],cmap_colours[6],cmap_colours[6],cmap_colours[6]]
            
            conds = ['RS', 'WM', 'Story', 'Math']
            
            accuracies = []
            sems = []
            
            #for axind, ax in enumerate(axs.flat):
            for axind in range(0,4):
                temp_acc = np.mean(accs[axind, 5:10])
                temp_sem = np.std(accs[axind, 5:10]) / np.sqrt(5)
                
                accuracies.append(temp_acc)
                sems.append(temp_sem)  # added this
                
                print(f'{acc_types[acc_type]} test accuracies and SEMs for spectra and {meas_cond}: ')
                print(temp_acc)
                print(temp_sem)
                
            ax.bar(freqs, accuracies, label=bar_labels, color=bar_colors, edgecolor='black', width=0.4)
            ax.errorbar(freqs, accuracies, yerr=sems, ecolor='black', elinewidth=0.8, ls='none')   # added this
            ax.set_ylabel('Identification accuracy')
            ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1])
            ax.set_ylim(0,1.05)
            ax.set_xticks(range(len(bar_labels)), labels = ['','','',''])
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
                
            plt.savefig(f"../../../../plots/brrrcross_testacc_spectra_{meas_cond}.pdf", format='pdf')
            plt.close()