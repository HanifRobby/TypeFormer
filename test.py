import torch
import numpy as np
from utils.misc import KeystrokeSessionTriplet, compute_eer
from torch.utils.data import DataLoader
from torch.autograd import Variable
import os
import json
import time
from utils.train_config import configs
from utils.test_config import test_configs
from model.Model import HARTrans
from sklearn.metrics.pairwise import euclidean_distances
from tqdm import tqdm

start_time = time.time()

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

os.makedirs(test_configs.results_dir, exist_ok=True)


TransformerModel = HARTrans(configs).double()

keystroke_dataset = np.load(test_configs.db_filename, allow_pickle=True)

TransformerModel.load_state_dict(torch.load(configs.model_filename))
TransformerModel.eval()

ds_e = KeystrokeSessionTriplet(keystroke_dataset[test_configs.num_validation_subjects:test_configs.num_validation_subjects+test_configs.num_test_subjects], length=test_configs.num_test_subjects, db=test_configs.db)


TransformerModel = TransformerModel.to(device)


embeddings = {}
for user in tqdm(range(len(ds_e)), desc="Computing embeddings"):
    embeddings[str(user)] = {}
    for enrolment_session in range(test_configs.total_num_sessions):
        input_data = Variable(torch.from_numpy(np.reshape(ds_e.Dataset[user][enrolment_session], (1, configs.sequence_length, configs.dimensionality)).astype(np.float64))).double()
        input_data = input_data.to(device)
        embedding = TransformerModel(input_data)
        embeddings[str(user)][str(enrolment_session)] = np.ravel(embedding.cpu().detach().numpy())

np.save(test_configs.results_dir + "test_embeddings_all_users.npy", embeddings)
embeddings = np.load(test_configs.results_dir + "test_embeddings_all_users.npy", allow_pickle=True).item()
#
genuine_distances = []
impostor_distances = []
for user in tqdm(list(embeddings.keys()), desc="Testing users (distances)"):
    enrolment_embs = list(embeddings[user].values())[:test_configs.enrolment_samples]
    test_embs = list(embeddings[user].values())[-test_configs.test_samples:]
    genuine_distances.append([np.mean(euclidean_distances(enrolment_embs, test_embs), axis = 0)])
    for impostor_user in [x for x in list(embeddings.keys()) if x != user]:
        impostor_test_embs = list(embeddings[impostor_user].values())[-test_configs.impostor_test_samples:]
        impostor_distances.append([np.mean(euclidean_distances(enrolment_embs, impostor_test_embs), axis=0)])

np.save(test_configs.results_dir + 'genuine_distances_{}.npy'.format(test_configs.enrolment_samples), np.array(genuine_distances, dtype = float))
np.save(test_configs.results_dir + 'impostor_distances_{}.npy'.format(test_configs.enrolment_samples), np.array(impostor_distances, dtype = float))

genuine_distances = np.ravel(np.load(test_configs.results_dir + 'genuine_distances_{}.npy'.format(test_configs.enrolment_samples), allow_pickle=True))
impostor_distances = np.ravel(np.load(test_configs.results_dir + 'impostor_distances_{}.npy'.format(test_configs.enrolment_samples), allow_pickle=True))

labels = np.array([0 for x in genuine_distances] + [1 for x in impostor_distances])
scores = np.concatenate((genuine_distances, impostor_distances))
eer, _, global_far_1, global_frr_1 = compute_eer(labels, scores)
print("Global EER (%):", np.round(100*eer, 2))

eers_per_user = []
far_1_per_user = []
frr_1_per_user = []

for user in tqdm(range(test_configs.num_test_subjects), desc="Computing per-user metrics"):
    user_scores = np.concatenate((np.ravel(genuine_distances[user * test_configs.test_samples:test_configs.test_samples * (user + 1)]), np.ravel(impostor_distances[user * (test_configs.num_test_subjects-1):(test_configs.num_test_subjects-1) * (user + 1)])))
    user_labels = np.array([0 for x in np.ravel(genuine_distances[user * test_configs.test_samples:test_configs.test_samples * (user + 1)])] + [1 for x in np.ravel(impostor_distances[user * (test_configs.num_test_subjects-1):(test_configs.num_test_subjects-1) * (user + 1)])])
    
    u_eer, _, u_far_1, u_frr_1 = compute_eer(user_labels, user_scores)
    
    eers_per_user.append(u_eer)
    far_1_per_user.append(u_far_1)
    frr_1_per_user.append(u_frr_1)

runtime_seconds = time.time() - start_time

results = {
    str(test_configs.enrolment_samples): {
        "E{}".format(test_configs.enrolment_samples): {
            "avg_eer": float(np.mean(eers_per_user)),
            "std_eer": float(np.std(eers_per_user)),
            "median_eer": float(np.median(eers_per_user)),
            "worst_eer": float(np.max(eers_per_user)),
            "best_eer": float(np.min(eers_per_user)),
            "global_eer": float(eer),
            "global_far_1": float(global_far_1),
            "global_frr_1": float(global_frr_1),
            "avg_far_1": float(np.mean(far_1_per_user)),
            "avg_frr_1": float(np.mean(frr_1_per_user)),
            "n_users": test_configs.num_test_subjects,
            "config": "E{}_{}".format(test_configs.enrolment_samples, test_configs.db),
            "E": test_configs.enrolment_samples,
            "runtime_seconds": runtime_seconds
        }
    }
}

mean_eer_per_user = np.mean(eers_per_user)
print("Mean Per-Subject EER (%):", np.round(100*mean_eer_per_user, 2))
print("Global EER (%):", np.round(100*eer, 2))
print("Global FAR @ 1% FRR (%):", np.round(100*global_far_1, 2))
print("Global FRR @ 1% FAR (%):", np.round(100*global_frr_1, 2))

output_path = os.path.join(test_configs.results_dir, "evaluation_results.json")
with open(output_path, "w") as f:
    json.dump(results, f, indent=4)
print(f"Metrics saved to {output_path}")
