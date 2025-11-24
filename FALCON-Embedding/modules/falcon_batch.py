# -------------------------------------------------------------------------------
# NAME:    FALCON
# REPO: https://github.com/lilv98/FALCON
# arxiv: https://arxiv.org/abs/2208.07628
#
# MODIDIED BY: Vladimir Zhurov 
# -------------------------------------------------------------------------------

from multiprocessing.sharedctypes import Value
from tabnanny import verbose
import torch
import pdb
import argparse
import os
import pandas as pd
import numpy as np
import random
import tqdm
import re
import pickle
import torch.utils.checkpoint as checkpoint
from sklearn.metrics import roc_auc_score
from sklearn.metrics import average_precision_score
from sklearn.metrics import precision_recall_curve
import warnings
warnings.filterwarnings('ignore')

class Early_stop:
	def __init__(self, *, min_delta=0.0, tolerance=0):
		self.count = 0
		self.stop = False
		
		self.min_delta = min_delta
		self.tolerance = tolerance
		
		self.best = float("inf")

	def check(self, current):
		self.count += 1
		if current < self.best - self.min_delta:
			self.count = 0
			self.best = current
		elif self.count >= self.tolerance:
			self.stop = True

		return self.stop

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

class FALCON(torch.nn.Module):
	def __init__(self, c_dict, e_dict, r_dict, cfg, device):
		super().__init__()
		self.c_dict = c_dict
		self.e_dict = e_dict
		self.r_dict = r_dict
		self.n_entity = len(e_dict) + cfg.anon_n + cfg.anon_r
		self.anon_e = cfg.anon_n + cfg.anon_r
		self.cfg = cfg
		
		self.c_embedding = torch.nn.Embedding(len(c_dict), cfg.emb_dim) 
		self.r_embedding = torch.nn.Embedding(len(r_dict), cfg.emb_dim)
		self.e_embedding = torch.nn.Embedding(len(e_dict), cfg.emb_dim)
		#self.fc_0 = torch.nn.Linear(cfg.emb_dim * 2, 1)
		self.fc_0 = torch.nn.Linear(cfg.emb_dim * 2, cfg.emb_dim)
		self.fc_1 = torch.nn.Linear(cfg.emb_dim, 1)
		
		torch.nn.init.xavier_uniform_(self.c_embedding.weight.data)
		torch.nn.init.xavier_uniform_(self.r_embedding.weight.data)
		torch.nn.init.xavier_uniform_(self.e_embedding.weight.data)
		torch.nn.init.xavier_uniform_(self.fc_0.weight.data)
		torch.nn.init.xavier_uniform_(self.fc_1.weight.data)
		
		self.max_measure = cfg.max_measure
		self.t_norm = cfg.t_norm
		self.nothing = torch.zeros(self.n_entity).to(device)
		self.residuum = cfg.residuum
		
		self.device = device

	def simple_and(self, x, y):
		if self.t_norm == 'product':
			return x * y
		elif self.t_norm == 'minmax':
			return torch.minimum(x, y)
		elif self.t_norm == 'luk':
			return torch.clamp(x + y - 1, min=0)
		else:
			raise ValueError
			
	def simple_or(self, x, y):
		if self.t_norm == 'product':
			return x + y - (x * y)
		elif self.t_norm == 'minmax':
			return torch.maximum(x, y)
		elif self.t_norm == 'luk':
			return torch.clamp(x + y, max=1)
		else:
			raise ValueError

	def simple_not(self, x):
		return 1-x
	
	def _logical_and(self, x, y):
		if self.t_norm == 'product':
			return x * y
		elif self.t_norm == 'minmax':
			return torch.minimum(x, y)
			#x = x.unsqueeze(dim=-2)
			#y = y.expand_as(x)
			#return torch.cat([x, y], dim=-2).min(dim=-2)[0]
		elif self.t_norm == 'luk':
			return torch.clamp(x + y - 1, min=0)
			#x = x.unsqueeze(dim=-2)
			#y = y.expand_as(x)
			#return (((x + y -1) > 0) * (x + y - 1)).squeeze(dim=-2)
		else:
			raise ValueError

	def _logical_or(self, x, y):
		if self.t_norm == 'product':
			return x + y - x * y
		elif self.t_norm == 'minmax':
			return torch.maximum(x, y)
			#x = x.unsqueeze(dim=-2)
			#y = y.expand_as(x)
			#return torch.cat([x, y], dim=-2).max(dim=-2)[0]
		elif self.t_norm == 'luk':
			return torch.clamp(x + y, max=1)
			#x = x.unsqueeze(dim=-2)
			#y = y.expand_as(x)
			#return 1 - ((((1-x) + (1-y) -1) > 0) * ((1-x) + (1-y) - 1)).squeeze(dim=-2)
		else:
			raise ValueError
	
	def _logical_not(self, x):
		return 1 - x
	
	def _logical_residuum(self, r_fs, c_fs):
		if self.residuum == 'notCorD':
			return self._logical_or(self._logical_not(r_fs), c_fs.unsqueeze(dim=-2))
		else:
			raise ValueError
	
	def _logical_exist(self, r_fs, c_fs):
		return self._logical_and(r_fs, c_fs).max(dim=-1)[0]

	def _logical_forall(self, r_fs, c_fs):
		return self._logical_residuum(r_fs, c_fs).min(dim=-1)[0]

	def _get_c_fs(self, c_emb, anon_e_emb):
		e_emb = torch.cat([self.e_embedding.weight, anon_e_emb], dim=0)
		c_emb = c_emb.expand_as(e_emb)
		emb = torch.cat([c_emb, e_emb], dim=-1)
		return torch.sigmoid(self.fc_1(torch.nn.functional.leaky_relu(self.fc_0(emb), negative_slope=0.1))).squeeze(dim=-1)
		#return torch.sigmoid(self.fc_0(emb)).squeeze(dim=-1) #Do for HPO?

	#HPO
	def _get_c_fs_batch(self, c_emb, anon_e_emb):
		e_emb = torch.cat([self.e_embedding.weight, anon_e_emb], dim=0).unsqueeze(dim=0).repeat(c_emb.size()[0], 1, 1)
		c_emb = c_emb.unsqueeze(dim=1).expand_as(e_emb)
		emb = torch.cat([c_emb, e_emb], dim=-1)
		return torch.sigmoid(self.fc_1(torch.nn.functional.leaky_relu(self.fc_0(emb), negative_slope=0.1))).squeeze(dim=-1)
		#return torch.sigmoid(self.fc_0(emb)).squeeze(dim=-1)
		
	def _get_r_fs(self, r_emb, anon_e_emb):
		e_emb = torch.cat([self.e_embedding.weight, anon_e_emb], dim=0)
		l_emb = (e_emb + r_emb.unsqueeze(dim=0)).unsqueeze(dim=1).repeat(1, self.n_entity, 1)
		r_emb = e_emb.unsqueeze(dim=0).repeat(self.n_entity, 1, 1)
		emb = torch.cat([l_emb, r_emb], dim=-1)
		return torch.sigmoid(self.fc_1(torch.nn.functional.leaky_relu(self.fc_0(emb), negative_slope=0.1))).squeeze(dim=-1)
		#return torch.sigmoid(self.fc_0(emb)).squeeze(dim=-1) #Do for HPO?
	
	#HPO
	def _get_r_fs_batch(self, r_emb, anon_e_emb):
		e_emb = torch.cat([self.e_embedding.weight, anon_e_emb], dim=0).unsqueeze(dim=0).repeat(r_emb.size()[0], 1, 1)
		l_emb = (e_emb + r_emb.unsqueeze(dim=1).expand_as(e_emb)).unsqueeze(dim=1).repeat(1, self.n_entity, 1, 1)
		r_emb = e_emb.unsqueeze(dim=2).repeat(1, 1, self.n_entity, 1)
		emb = torch.cat([l_emb, r_emb], dim=-1)
		return torch.sigmoid(self.fc_1(torch.nn.functional.leaky_relu(self.fc_0(emb), negative_slope=0.1))).squeeze(dim=-1)
		#return torch.sigmoid(self.fc_0(emb)).squeeze(dim=-1)

	def forward(self, axiom, anon_e_emb):
		if axiom[0] == '<' or axiom == 'owl:Thing':
			c_id = torch.tensor(self.c_dict[axiom]).to(self.device)
			c_emb = self.c_embedding(c_id)
			# ret = self._get_c_fs(c_emb, anon_e_emb)
			ret = checkpoint.checkpoint(self._get_c_fs, c_emb, anon_e_emb)
			return ret
		
		elif axiom == 'owl:Nothing':
			return self.nothing
		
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
			right = ' '.join(axiom_parts[ridge + 1:])[:-1]
			rights = get_rights(right)
			ret = self._logical_and(self.forward(left, anon_e_emb), self.forward(rights[0], anon_e_emb))
			if len(rights) > 1:
				for every_right_id in range(1, len(rights)):
					ret = self._logical_and(ret, self.forward(rights[every_right_id], anon_e_emb))
			return ret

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
			right = ' '.join(axiom_parts[ridge + 1:])[:-1]
			rights = get_rights(right)
			ret = self._logical_or(self.forward(left, anon_e_emb), self.forward(rights[0], anon_e_emb))
			if len(rights) > 1:
				for every_right_id in range(1, len(rights)):
					ret = self._logical_or(ret, self.forward(rights[every_right_id], anon_e_emb))
			return ret

		elif axiom[:22] == 'ObjectSomeValuesFrom(<':
			axiom_parts = axiom.split(' ')
			r_id = torch.tensor(self.r_dict[axiom_parts[0][21:]]).to(self.device)
			r_emb = self.r_embedding(r_id)
			# r_fs = self._get_r_fs(r_emb, anon_e_emb)
			r_fs = checkpoint.checkpoint(self._get_r_fs, r_emb, anon_e_emb)
			right = ' '.join(axiom_parts[1:])[:-1]
			return self._logical_exist(r_fs, self.forward(right, anon_e_emb))

		elif axiom[:21] == 'ObjectAllValuesFrom(<':
			axiom_parts = axiom.split(' ')
			r_id = torch.tensor(self.r_dict[axiom_parts[0][20:]]).to(self.device)
			r_emb = self.r_embedding(r_id)
			# r_fs = self._get_r_fs(r_emb, anon_e_emb)
			r_fs = checkpoint.checkpoint(self._get_r_fs, r_emb, anon_e_emb)
			right = ' '.join(axiom_parts[1:])[:-1]
			return self._logical_forall(r_fs, self.forward(right, anon_e_emb))

		elif axiom[:19] == 'ObjectComplementOf(':
			return self._logical_not(self.forward(axiom[19:-1], anon_e_emb))

		elif axiom[:38] == 'ObjectSomeValuesFrom(ObjectInverseOf(<':
			return self.nothing #IDO has problems
			
			axiom_parts = axiom.split(' ')
			#print(axiom_parts[0][37:-1])
			r_emb = self._logical_not(self.forward(axiom_parts[0][37:-1], anon_e_emb))
			
			r_fs = self._get_r_fs(r_emb, anon_e_emb)
			right = ' '.join(axiom_parts[1:])[:-1]
			return self._logical_forall(r_fs, self.forward(right, anon_e_emb))
	
		else:
			raise ValueError
	
	def forward_name(self, x, anon_e_emb):
		c_emb_left = self.c_embedding(x[:, 0])
		c_emb_right = self.c_embedding(x[:, 2])
		fs_left = self._get_c_fs_batch(c_emb_left, anon_e_emb)
		fs_right = self._get_c_fs_batch(c_emb_right, anon_e_emb)
		return self.get_cc_loss(self._logical_and(fs_left, self._logical_not(fs_right))).mean()

	def get_cc_loss(self, fs):
		if self.max_measure == 'max':
			return - torch.log(1 - fs.max(dim=-1)[0] + 1e-10)
		elif self.max_measure[:5] == 'pmean':
			p = int(self.max_measure[-1])
			return - torch.log(1 - ((fs ** p).mean(dim=-1))**(1/p) + 1e-10)
		else:
			raise ValueError
			
	def forward_abox_ec(self, x, anon_e_emb):
		e_emb = self.e_embedding(x[:, :, 0])		
		r_emb = self.r_embedding(x[0, 0, 1])
		c_emb = self.c_embedding(x[:, 0, 2])
		r_fs = self._get_c_fs_batch((e_emb + r_emb).view(-1, e_emb.size()[-1]), anon_e_emb).view(e_emb.size()[0], e_emb.size()[1], -1)
		c_fs = self._get_c_fs_batch(c_emb, anon_e_emb).unsqueeze(dim=1)
		dofm = self._logical_exist(r_fs, c_fs)
		return ( - torch.log(dofm[:, 0] + 1e-10).mean() - torch.log(1 - dofm[:, 1:] + 1e-10).mean()) / 2

	def forward_abox_ec_created(self, x):
		e_emb = self.e_embedding(x[:, :, 0])
		c_emb = self.c_embedding(x[:, :, 1])
		emb = torch.cat([c_emb, e_emb], dim=-1)
		if self.cfg.loss_type == 'c':
			#dofm = torch.sigmoid(self.fc_0(emb)).squeeze(dim=-1)
			dofm = torch.sigmoid(self.fc_1(torch.nn.functional.leaky_relu(self.fc_0(emb), negative_slope=0.1))).squeeze(dim=-1)
			return ( - torch.log(dofm[:, 0] + 1e-10).mean() - torch.log(1 - dofm[:, 1:] + 1e-10).mean()) / 2
		elif self.cfg.loss_type == 'r':
			#dofm = self.fc_0(emb).squeeze(dim=-1)
			dofm = self.fc_1(torch.nn.functional.leaky_relu(self.fc_0(emb), negative_slope=0.1)).squeeze(dim=-1)
			return - torch.nn.functional.logsigmoid(dofm[:, 0].unsqueeze(dim=-1) - dofm[:, 1:]).mean()
		else:
			raise ValueError			

	def forward_ggi(self, x, stage='train'):
		e_1_emb = self.e_embedding(x[:, :, 0])
		r_emb = self.r_embedding(x[:, :, 1])
		e_2_emb = self.e_embedding(x[:, :, 2])
		emb = torch.cat([e_1_emb + r_emb, e_2_emb], dim=-1)
		if stage == 'train':
			if self.cfg.loss_type == 'c':
				#dofm = torch.sigmoid(self.fc_0(emb)).squeeze(dim=-1)
				dofm = torch.sigmoid(self.fc_1(torch.nn.functional.leaky_relu(self.fc_0(emb), negative_slope=0.1))).squeeze(dim=-1)
				return ( - torch.log(dofm[:, 0] + 1e-10).mean() - torch.log(1 - dofm[:, 1:] + 1e-10).mean()) / 2
			elif self.cfg.loss_type == 'r':
				#dofm = self.fc_0(emb).squeeze(dim=-1)
				dofm = self.fc_1(torch.nn.functional.leaky_relu(self.fc_0(emb), negative_slope=0.1)).squeeze(dim=-1)
				return - torch.nn.functional.logsigmoid(dofm[:, 0].unsqueeze(dim=-1) - dofm[:, 1:]).mean()
			else:
				raise ValueError
		elif stage == 'test':
			#return torch.sigmoid(self.fc_0(emb)).flatten()
			return torch.sigmoid(self.fc_1(torch.nn.functional.leaky_relu(self.fc_0(emb), negative_slope=0.1))).flatten()

	#NEEDS FIXING
	def get_ec_loss(self, axiom):
		axiom = axiom.split(' ')
		e, c = axiom[0], axiom[1]
		e_id = self.e_dict[e]
		c_id = self.c_dict[c]
		e_emb = self.e_embedding.weight[e_id]
		c_emb = self.c_embedding.weight[c_id]
		emb = torch.cat([c_emb, e_emb])
		dofm = torch.sigmoid(self.fc_1(torch.nn.functional.leaky_relu(self.fc_0(emb), negative_slope=0.1))).squeeze(dim=-1)
		return - torch.log(dofm + 1e-10) 

	#NEEDS FIXING
	def get_ee_loss(self, axiom):
		axiom = axiom.split(' ')
		e_1, r, e_2 = axiom[0], axiom[1], axiom[2]
		e_1_id = self.e_dict[e_1]
		r_id = self.r_dict[r]
		e_2_id = self.e_dict[e_2]
		e_1_emb = self.e_embedding.weight[e_1_id]
		r_emb = self.r_embedding.weight[r_id]
		e_2_emb = self.e_embedding.weight[e_2_id]
		emb = torch.cat([e_1_emb + r_emb, e_2_emb])
		dofm = torch.sigmoid(self.fc_1(torch.nn.functional.leaky_relu(self.fc_0(emb), negative_slope=0.1))).squeeze(dim=-1)
		
		emb_neg = torch.cat([e_2_emb + r_emb, e_1_emb])
		dofm_neg = torch.sigmoid(self.fc_1(torch.nn.functional.leaky_relu(self.fc_0(emb_neg), negative_slope=0.1))).squeeze(dim=-1)
		return - torch.log(dofm + 1e-10) - torch.log(1 - dofm_neg + 1e-10) 

	#Added by Vladimir to run tests
	#Update for big scenario (look at forward_abox_ec)
	def custom_get_class_emb_str(self, class_str):
		c_id = self.c_dict[class_str]
		c_emb = self.c_embedding.weight[c_id]
		
		return c_id, c_emb
		
	def custom_get_entity_emb_str(self, entity_str):
		e_id = self.e_dict[entity_str]
		e_emb = self.e_embedding.weight[e_id]
		
		return e_id, e_emb
	
	def custom_get_class_emb_id(self, class_id):
		c_emb = self.c_embedding.weight[class_id]
		
		return c_emb
		
	def custom_get_entity_emb_id(self, entity_id):
		e_emb = self.e_embedding.weight[entity_id]
		
		return e_emb
		
	def membership(self, entitiy_str, class_str):
		e_id = self.e_dict[entitiy_str]
		c_id = self.c_dict[class_str]
		
		e_emb = self.e_embedding.weight[e_id]
		c_emb = self.c_embedding.weight[c_id]
		#print(self.c_embedding.weight[0])
		
		emb = torch.cat([c_emb, e_emb], dim = -1)
		
		memb = torch.sigmoid(self.fc_1(torch.nn.functional.leaky_relu(self.fc_0(emb), negative_slope=0.1))).squeeze(dim=-1)
		return memb.item()

	def membership_embf(self, e_emb, c_emb):
		emb = torch.cat([c_emb, e_emb], dim = -1)
		memb = torch.sigmoid(self.fc_1(torch.nn.functional.leaky_relu(self.fc_0(emb), negative_slope=0.1))).squeeze(dim=-1)
		return memb

	def membership_embq(self, e_emb, c_emb):
		c_emb = c_emb.expand_as(e_emb)
		emb = torch.cat([c_emb, e_emb], dim = -1)
		memb = torch.sigmoid(self.fc_1(torch.nn.functional.leaky_relu(self.fc_0(emb), negative_slope=0.1))).squeeze(dim=-1)
		return memb

		#return torch.sigmoid(self.fc_0(emb)).squeeze(dim=-1)
		#dofm = torch.sigmoid(self.fc_0(emb)).squeeze(dim=-1)
		#return ( - torch.log(dofm[:, 0] + 1e-10).mean() - torch.log(1 - dofm[:, 1:] + 1e-10).mean()) / 2
	
	def membership_emb(self, emb):
		return torch.sigmoid(self.fc_1(torch.nn.functional.leaky_relu(self.fc_0(emb), negative_slope=0.1))).squeeze(dim=-1)


def parse_args(args=None):
	parser = argparse.ArgumentParser()
	parser.add_argument('--onto', default="pizza", type=str, help="pizza, hp, fma")
	
	#Other
	parser.add_argument('--verbose', default=1, type=int)
	parser.add_argument('--backup', default=1, type=int)
	
	# Untunable
	#parser.add_argument('--onto_loc', default='./ontologies', type=str)
	#parser.add_argument('--world_loc', default='./world', type=str)
	#parser.add_argument('--tmp_loc', default='./tmp', type=str)
	#parser.add_argument('--model_loc', default='./models', type=str)
	parser.add_argument('--gpu', default=0, type=int)
	
	parser.add_argument('--lr', default=0.0, type=float) #Learning Rate
	parser.add_argument('--wd', default=0.0, type=float) #Weight decay
	parser.add_argument('--emb_dim', default=0, type=int) #Embedding dimension
	parser.add_argument('--anon_e', default=4, type=int)
	parser.add_argument('--anon_n', default=0, type=int) #anonymous entities created with noise
	parser.add_argument('--anon_r', default=0, type=int) #anonymous entities created by random (xavier_uniform distribution) 
	parser.add_argument('--t_norm', default='', type=str, help='product, minmax, luk, or NN')
	parser.add_argument('--max_measure', default='', type=str) #max or pmean
	parser.add_argument('--max_steps', default=0, type=int)
	parser.add_argument('--valid_interval', default=0, type=int) #How often loss is calculated
	parser.add_argument('--residuum', default='', type=str) #notCorD
	parser.add_argument('--tolerance', default=0, type=int) #Number of intervals required for min delta improvement
	parser.add_argument('--min_loss', default=0.0, type=float)
	parser.add_argument('--min_delta', default=0.0, type=float)
	parser.add_argument('--size', default=250, type=int) #Size of embedding generated from membership
	parser.add_argument('--emb_type', default='noise', type=str, help='exact, random, noise') #How entities are sampled for the membership embedding
	parser.add_argument('--data_root', default = './ontologies/', type=str)
	parser.add_argument('--n_abox_ec_created', default=1000, type=int) #Number of class entities created
	parser.add_argument('--n_e', default=0, type=int) #Number of entities used in model
	parser.add_argument('--num_ng', default=8, type=int)
	parser.add_argument('--bs_kgc', default=64, type=int)
	parser.add_argument('--bs_ee', default=64, type=int)
	parser.add_argument('--bs_ec', default=64, type=int)
	parser.add_argument('--bs_tbox_name', default=64, type=int)
	parser.add_argument('--bs_tbox_desc', default=4, type=int)
	parser.add_argument('--loss_type', default='c', type=str)
	
	return parser.parse_args(args)

if __name__ == '__main__':
	cfg = parse_args()
	print('Version for use in jupyter notebook: train_model')