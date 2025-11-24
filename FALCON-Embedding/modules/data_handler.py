# -------------------------------------------------------------------------------
# NAME: FALCON DATA HANDLER
# REPO: https://github.com/lilv98/FALCON
# arxiv: https://arxiv.org/abs/2208.07628
#
# MODIDIED BY: Vladimir Zhurov 
# -------------------------------------------------------------------------------

import torch
import pandas as pd
import numpy as np
import random
import re
import pickle
import torch.utils.checkpoint as checkpoint
from sklearn.metrics import roc_auc_score
from sklearn.metrics import average_precision_score
from sklearn.metrics import precision_recall_curve
import warnings

class AboxECDataset(torch.utils.data.Dataset):
	def __init__(self, cfg, data, e_dict):
		super().__init__()
		self.cfg = cfg
		self.e_dict = e_dict
		self.data = torch.tensor(data.values)
		self.all_candidate = torch.arange(len(e_dict)).unsqueeze(dim=-1)
		self.neg_shape = torch.zeros(self.cfg.num_ng, 1)
	
	def __len__(self):
		return len(self.data)
	
	def __getitem__(self, idx):
		pos = self.data[idx]
		negs = self.all_candidate[torch.randint(len(self.e_dict), (self.cfg.num_ng,))]
		replace_head = torch.cat([negs, pos[1].expand_as(self.neg_shape), pos[2].expand_as(self.neg_shape)], dim=-1)
		return torch.cat([pos.unsqueeze(dim=0), replace_head], dim=0)

class AboxECCreatedDataset(torch.utils.data.Dataset):
	def __init__(self, cfg, data, e_dict):
		super().__init__()
		self.cfg = cfg
		self.e_dict = e_dict
		self.data = torch.tensor(data.values)
		self.all_candidate = torch.arange(len(e_dict)).unsqueeze(dim=-1)
		self.neg_shape = torch.zeros(self.cfg.num_ng, 1)
	
	def __len__(self):
		return len(self.data)
	
	def __getitem__(self, idx):
		pos = self.data[idx]
		negs = self.all_candidate[torch.randint(len(self.e_dict), (self.cfg.num_ng,))]
		replace_head = torch.cat([negs, pos[1].expand_as(self.neg_shape)], dim=-1)
		return torch.cat([pos.unsqueeze(dim=0), replace_head], dim=0)

class NaiveDataset(torch.utils.data.Dataset):
	def __init__(self, data):
		super().__init__()
		self.data = data
	
	def __len__(self):
		return len(self.data)
	
	def __getitem__(self, idx):
		return self.data[idx]

def iterator(dataloader):
	while True:
		for data in dataloader:
			yield data





def load_obj(path):
	with open(path, 'rb') as f:
		return pickle.load(f)

def save_obj(obj, path):
	with open(path, 'wb') as f:
		pickle.dump(obj, f, pickle.HIGHEST_PROTOCOL)

def get_rights(right):
	ridges = []
	axiom_parts = right.split(' ')
	counter = 0
	for i, part in enumerate(axiom_parts):
		counter += part.count('(')
		counter -= part.count(')')
		if counter == 0:
			ridges.append(i)
	if len(ridges) == 1:
		return [right]
	elif len(ridges) > 1:
		rights = []
		for i in range(len(ridges)):
			if i == 0:
				rights.append(' '.join(axiom_parts[: ridges[0] + 1]))
			else:
				rights.append(' '.join(axiom_parts[ridges[i - 1] + 1: ridges[i] + 1]))
		return rights
	else:
		raise ValueError

def get_all_concepts_and_relations(axiom, all_concepts, all_relations):
	
	if axiom[0] == '<' or axiom == 'owl:Thing':
		all_concepts.add(axiom)
		
	elif axiom == 'owl:Nothing':
		pass
	
	elif axiom[:21] == 'ObjectIntersectionOf(':
		axiom_parts = axiom.split(' ')
		counter = 0
		for i, part in enumerate(axiom_parts):
			counter += part.count('(')
			counter -= part.count(')')
			if counter == 1:
				ridge = i
				break
		left = ' '.join(axiom_parts[:ridge + 1])[21:]
		get_all_concepts_and_relations(left, all_concepts, all_relations)
		right = ' '.join(axiom_parts[ridge + 1:])[:-1]
		rights = get_rights(right)
		for every_right in rights:
			get_all_concepts_and_relations(every_right, all_concepts, all_relations)
		
	elif axiom[:14] == 'ObjectUnionOf(':
		axiom_parts = axiom.split(' ')
		counter = 0
		for i, part in enumerate(axiom_parts):
			counter += part.count('(')
			counter -= part.count(')')
			if counter == 1:
				ridge = i
				break
		left = ' '.join(axiom_parts[:ridge + 1])[14:]
		get_all_concepts_and_relations(left, all_concepts, all_relations)
		right = ' '.join(axiom_parts[ridge + 1:])[:-1]
		rights = get_rights(right)
		for every_right in rights:
			get_all_concepts_and_relations(every_right, all_concepts, all_relations)
		
	elif axiom[:22] == 'ObjectSomeValuesFrom(<':
		axiom_parts = axiom.split(' ')
		all_relations.add(axiom_parts[0][21:])
		right = ' '.join(axiom_parts[1:])[:-1]
		get_all_concepts_and_relations(right, all_concepts, all_relations)
		
	elif axiom[:21] == 'ObjectAllValuesFrom(<':
		axiom_parts = axiom.split(' ')
		all_relations.add(axiom_parts[0][20:])
		right = ' '.join(axiom_parts[1:])[:-1]
		get_all_concepts_and_relations(right, all_concepts, all_relations)
		
	elif axiom[:19] == 'ObjectComplementOf(':
		get_all_concepts_and_relations(axiom[19:-1], all_concepts, all_relations)
	elif axiom[:38] == 'ObjectSomeValuesFrom(ObjectInverseOf(<':
		pass
	else:
		raise ValueError

def extract_nodes(cfg, tbox_path):
	outliers = ['ObjectOneOf', 'ObjectHasSelf', 'ObjectHasValue', 'ObjectMinCardinality', 'ObjectExactCardinality']
	tbox_all = []
	tbox_name_str = []
	tbox_name_list = []
	tbox_desc = []
	with open(tbox_path) as f:
		for line in f:
			line = line.strip('\n')
			flag = 0
			for outlier in outliers:
				if outlier in line:
					flag = 1
					break
			if flag == 0:
				name_match = re.match(r'ObjectIntersectionOf\(<(.*)> ObjectComplementOf\(<(.*)>\)\)', line, re.M|re.I)
				name_match_thing = re.match(r'ObjectIntersectionOf\(<(.*)> ObjectComplementOf\(owl:Thing\)\)', line, re.M|re.I)
				if name_match:
					matched = name_match.groups()
					tbox_name_list.append([f'<{matched[0]}>', 'subClassOf', f'<{matched[1]}>'])
					tbox_name_str.append(line)
					tbox_all.append(line)
				elif name_match_thing:
					matched = name_match_thing.groups()
					tbox_name_list.append([f'<{matched[0]}>','subClassOf', f'owl:Thing'])
					tbox_name_str.append(line)
					tbox_all.append(line)
				else:
					tbox_desc.append(line)
					tbox_all.append(line)
	all_concepts = set()
	all_relations = set()
	for axiom in tbox_name_str:
		get_all_concepts_and_relations(axiom, all_concepts, all_relations)
	for axiom in tbox_desc:
		get_all_concepts_and_relations(axiom, all_concepts, all_relations)
	assert len(tbox_name_list) == len(tbox_name_str)
	return pd.DataFrame(tbox_name_list, columns=['h', 'r', 't']), tbox_desc, tbox_all, all_concepts, all_relations

def read_tbox_test(cfg, filename):
	ret = []
	with open(cfg.data_root + filename) as f:
		for line in f:
			line = line.strip('\n')
			ret.append(line)
	all_concepts = set()
	all_relations = set()
	for axiom in ret:
		get_all_concepts_and_relations(axiom, all_concepts, all_relations)
	return ret, all_concepts

u = """
def read_abox_ee(cfg):
	ret = []
	# ['INTERACTOR_A', 'INTERACTOR_B', 'OFFICIAL_SYMBOL_A', 'OFFICIAL_SYMBOL_B', 'ALIASES_FOR_A', 'ALIASES_FOR_B', 
	# 'EXPERIMENTAL_SYSTEM', 'SOURCE', 'PUBMED_ID', 'ORGANISM_A_ID', 'ORGANISM_B_ID']
	with open(cfg.data_root + 'BIOGRID-ALL-4.4.211.tab.txt') as f:
		for line in f:
			line = line.strip().split('\t')
			if len(line) == 11:
				ret.append([line[2], 'interactWith', line[3]])
	ret = pd.DataFrame(ret, columns=['h', 'r', 't']).drop_duplicates()
	return ret


def read_abox_ec(cfg):
	ret = []
	# ['#Format: entrez-gene-id', 'entrez-gene-symbol', 'HPO-Term-ID', 'HPO-Term-Name', 
	# 'Frequency-Raw', 'Frequency-HPO', 'Additional Info from G-D source', 'G-D source', 'disease-ID for link']
	with open(cfg.data_root + 'genes_to_phenotype.txt') as f:
		for line in f:
			line = line.strip().split('\t')
			if len(line) > 1:
				ret.append([line[1], 'hasPhenotype', line[2]])
	ret = pd.DataFrame(ret, columns=['h', 'r', 't']).drop_duplicates()
	ret.t = ret.t.map(lambda x: '<http://purl.obolibrary.org/obo/' + x.split(':')[0] + '_' + x.split(':')[1] + '>')
	return ret
"""

def concept_replacer(axiom, all_concepts):
	
	if (axiom[0] == '<') or (axiom == 'owl:Nothing') or (axiom == 'owl:Thing'):
		ret = random.choice(all_concepts)
		while 'Mysterious' in ret:
			ret = random.choice(all_concepts)
		return ret
	
	elif axiom[:21] == 'ObjectIntersectionOf(':
		axiom_parts = axiom.split(' ')
		counter = 0
		for i, part in enumerate(axiom_parts):
			counter += part.count('(')
			counter -= part.count(')')
			if counter == 1:
				ridge = i
				break
		left = ' '.join(axiom_parts[:ridge + 1])[21:]
		left_replaced = concept_replacer(left, all_concepts)
		ret = [left_replaced]
		right = ' '.join(axiom_parts[ridge + 1:])[:-1]
		rights = get_rights(right)
		for every_right in rights:
			ret.append(concept_replacer(every_right, all_concepts))
		return 'ObjectIntersectionOf(' + ' '.join(ret) + ')'
		
	elif axiom[:14] == 'ObjectUnionOf(':
		axiom_parts = axiom.split(' ')
		counter = 0
		for i, part in enumerate(axiom_parts):
			counter += part.count('(')
			counter -= part.count(')')
			if counter == 1:
				ridge = i
				break
		left = ' '.join(axiom_parts[:ridge + 1])[14:]
		left_replaced = concept_replacer(left, all_concepts)
		ret = [left_replaced]
		right = ' '.join(axiom_parts[ridge + 1:])[:-1]
		rights = get_rights(right)
		for every_right in rights:
			ret.append(concept_replacer(every_right, all_concepts))
		return 'ObjectUnionOf(' + ' '.join(ret) + ')'
		
	elif axiom[:22] == 'ObjectSomeValuesFrom(<':
		axiom_parts = axiom.split(' ')
		right = ' '.join(axiom_parts[1:])[:-1]
		return axiom_parts[0] + ' ' + concept_replacer(right, all_concepts) + ')'
		
	elif axiom[:21] == 'ObjectAllValuesFrom(<':
		axiom_parts = axiom.split(' ')
		right = ' '.join(axiom_parts[1:])[:-1]
		return axiom_parts[0] + ' ' + concept_replacer(right, all_concepts) + ')'
	
	elif axiom[:19] == 'ObjectComplementOf(':
		return 'ObjectComplementOf(' + concept_replacer(axiom[19:-1], all_concepts) + ')'
		
	else:
		raise ValueError

def tbox_test_neg_generator(tbox, all_concepts, k):
	ret = []
	for _ in range(k):
		axiom_pos = random.choice(tbox)
		axiom_neg = concept_replacer(axiom_pos, all_concepts)
		while axiom_neg in tbox:
			axiom_neg = concept_replacer(axiom_pos, all_concepts)
		ret.append(axiom_neg)
	return ret

def get_abox_ec_created(all_concepts, k):
	ret = []
	counter = 0
	for concept in all_concepts:
		if counter < k:
			ret.append([concept[:-1] + '_1>', concept])
			counter += 1
	return pd.DataFrame(ret, columns=['h', 't'])

def get_data(cfg, tbox_path):
	tbox_name_train, tbox_desc_train, tbox_all, all_concepts, tbox_relations_train = extract_nodes(cfg, tbox_path)
	#tbox_test_pos, all_concepts_test = read_tbox_test(cfg, filename='TBoxInferred.txt')
	#tbox_all = tbox_all + tbox_test_pos
	#tbox_test_pos = tbox_test_pos[:1000]
	#assert all_concepts == (all_concepts_test | all_concepts)
	#try:
	#	tbox_test_neg = []
	#	with open(cfg.data_root + 'tbox_test_neg.txt') as f:
	#		for line in f:
	#			tbox_test_neg.append(line.strip('\n'))
	#except:
	#	tbox_test_neg = tbox_test_neg_generator(tbox_all, list(all_concepts), k=len(tbox_test_pos))
	#	with open(cfg.data_root + 'tbox_test_neg.txt', 'w') as f:
	#		for axiom in tbox_test_neg:
	#			f.write("%s\n" % axiom)
	#abox_ee = read_abox_ee(cfg)
	abox_ee = pd.DataFrame([], columns=['h', 'r', 't']).drop_duplicates()
	#abox_ec = read_abox_ec(cfg)
	abox_ec = pd.DataFrame([], columns=['h', 'r', 't']).drop_duplicates()
	
	abox_ec_created = get_abox_ec_created(all_concepts, k=cfg.n_abox_ec_created)
	created_entities = set(abox_ec_created.h.unique())

	all_entities = set(abox_ec.h.unique()[:cfg.n_e]) 
	all_relations = tbox_relations_train | set(['subClassOf', 'interactWith', 'hasPhenotype'])

	abox_ec = abox_ec[abox_ec.h.isin(all_entities)]
	abox_ec = abox_ec[abox_ec.t.isin(all_concepts)]
	abox_ee = abox_ee[abox_ee.h.isin(all_entities)]
	abox_ee = abox_ee[abox_ee.t.isin(all_entities)]

	c_dict = {k: v for v, k in enumerate(all_concepts)}
	e_dict = {k: v for v, k in enumerate(all_entities)}
	e_dict_created = {k: v + len(e_dict) for v, k in enumerate(created_entities)}
	e_dict_more = {**e_dict, **e_dict_created}
	r_dict = {k: v for v, k in enumerate(all_relations)}
	
	# id mapper
	tbox_name_train.h = tbox_name_train.h.map(c_dict)
	tbox_name_train.r = tbox_name_train.r.map(r_dict)
	tbox_name_train.t = tbox_name_train.t.map(c_dict)
	
	abox_ec.h = abox_ec.h.map(e_dict)
	abox_ec.r = abox_ec.r.map(r_dict)
	abox_ec.t = abox_ec.t.map(c_dict)
	
	abox_ec_created.h = abox_ec_created.h.map(e_dict_more)
	abox_ec_created.t = abox_ec_created.t.map(c_dict)

	abox_ee.h = abox_ee.h.map(e_dict)
	abox_ee.r = abox_ee.r.map(r_dict)
	abox_ee.t = abox_ee.t.map(e_dict)
	
	
	# abox splitter
	#try:
	#	abox_ee_train = load_obj(cfg.data_root + 'abox_ee_train.pkl')
	#	abox_ee_test = load_obj(cfg.data_root + 'abox_ee_test.pkl')
	#except:
	#	print('New GGI Split!', flush=True)
	#	abox_ee_test = abox_ee[np.random.rand(len(abox_ee)) < 0.2].sample(frac=1)
	#	abox_ee_train = pd.concat([abox_ee, abox_ee_test]).drop_duplicates(keep=False)
	#	save_obj(abox_ee_train, cfg.data_root + 'abox_ee_train.pkl')
	#	save_obj(abox_ee_test, cfg.data_root + 'abox_ee_test.pkl')
	
	already_ts_dict = {}
	already_hs_dict = {}
	#already_ts = abox_ee_train.groupby(['h', 'r'])['t'].apply(list).reset_index(name='ts').values
	#already_hs = abox_ee_train.groupby(['t', 'r'])['h'].apply(list).reset_index(name='hs').values
	#for record in already_ts:
	#	already_ts_dict[(record[0], record[1])] = record[2]
	#for record in already_hs:
	#	already_hs_dict[(record[0], record[1])] = record[2]
	
	#return tbox_name_train, tbox_desc_train, tbox_test_pos, tbox_test_neg, abox_ec, abox_ec_created, abox_ee_train, abox_ee_test, c_dict, e_dict, e_dict_more, r_dict, already_ts_dict, already_hs_dict
	return tbox_name_train, tbox_desc_train, abox_ec, abox_ec_created, c_dict, e_dict, e_dict_more, r_dict, already_ts_dict, already_hs_dict
