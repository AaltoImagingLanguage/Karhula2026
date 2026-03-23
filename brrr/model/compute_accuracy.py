import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def compute_accuracy(observations = None, n_subjects = None, dist_metric = 'cosine_dist'):
    """
    Inputs: 
    - observations: data matrix that contains two observations per subject consecutively in the rows, and features in the columns
    - n_subjects: number of subjects as int
    - dist_metric: either 'cosine_dist' or 'pearson', depending on the wanted accuracy dist_metric
    Outputs:
    - Two accuracy values using both observation sets as targets
    """
    # Split observations into two matrices
    mat1 = observations[range(0, observations.shape[0], 2),:]
    mat2 = observations[range(1, observations.shape[0], 2),:]

    # Compute distance matrix and correct identifications according to the requested dist_metric
    # Accuracy is computed both ways, i.e., iteratively comparing observations from set 1 to all observations of set 2 and vice versa
    if dist_metric == 'cosine_dist':
        cosdist = 1 - np.array(cosine_similarity(mat1, mat2))
        correct1 = 0
        for i in range(0, cosdist.shape[0]):
            if np.argmin(cosdist[i, :]) == i:
                correct1 += 1
        
        cosdist = 1 - np.array(cosine_similarity(mat2, mat1))
        correct2 = 0
        for i in range(0, cosdist.shape[0]):
            if np.argmin(cosdist[i, :]) == i:
                correct2 += 1
                
    elif dist_metric == 'pearson':
        pearcor = np.corrcoef(mat1, mat2)[0:mat1.shape[0], mat1.shape[0]:]
        correct1 = 0
        for i in range(0, pearcor.shape[0]):
            if np.argmax(pearcor[i, :]) == i:
                correct1 += 1
        
        pearcor = np.corrcoef(mat2, mat1)[0:mat1.shape[0], mat1.shape[0]:]
        correct2 = 0
        for i in range(0, pearcor.shape[0]):
            if np.argmax(pearcor[i, :]) == i:
                correct2 += 1
                
    else:
        print('Use either str(cosine_dist) or str(pearson) as dist_metric!')
    # Return the mean of the two accuracy values
    return np.mean([correct1 / n_subjects, correct2 / n_subjects])