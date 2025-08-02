import pickle


import os
filenames=[]
for i in os.listdir('data'):
    path_i=os.path.join('data',i)
    for j in os.listdir(path_i):
        path_j=os.path.join(path_i,j)
        for q in os.listdir(path_j):
            path_q=os.path.join(path_j,q)
            filenames.append(path_q)



print(filenames)
with open('filenames.pkl', 'wb') as handle:
    pickle.dump(filenames, handle)