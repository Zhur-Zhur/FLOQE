# -------------------------------------------------------------------------------
# NAME:    Test_Handler
# PURPOSE: Run tests on membership embeddings
# CREATOR: Vladimir Zhurov
# -------------------------------------------------------------------------------

import random
import csv
from tqdm.notebook import tqdm 

class Test_Handler():
	def __init__(self, embedding_paths, ontology_handler, fuzzy_logic_methods):
		self.embedding_paths = embedding_paths
		self.oh = ontology_handler
		self.fl = fuzzy_logic_methods

		#Testing Parameters
		self.emb_sizes = [10000, 5000, 1000, 500, 250, 100, 50]
		self.emb_default = 500
		self.tnorm_types = ['product', 'minmax', 'luk']
		self.tnorm_default = 'product'
		self.sim_measures = ['e_distance', 'cosine', 'dot']
		self.sim_default = 'e_distance'
		
		self.k = 10
		self.er_up = 0.8
		self.er_down = 0.2
		self.max_children = float('inf')

		self.union_ss = 100
		self.intersection_ss = 100
		self.subsumption_ss = 100
		self.disjoint_ss = 100
		self.reverse_step_ss = 100
		self.random_walk_ss = 100
		self.random_walk_limit = 10
		self.random_walk_batch = 3

		self.union_sample = []
		self.intersection_sample = []
		self.subsumption_sample = []
		self.disjoint_sample = []
		self.reverse_step_sample = []
		self.random_walk_sample = []
		
		self.seed = -1
		self.key_offset = 1

	def get_rank_score(self, iri, scores):
		index = 0
		for i in range(len(scores)):
			if iri == scores[i]['iri']:
				return i+1, scores[i]['score']
		raise Exception(f"Could not fine: {target}")

	def calc_overlap(self, scores_l, scores_r):
		overlap = 0
		for s_l in scores_l:
			for s_r in scores_r:
				if s_l['iri'] == s_r['iri']:
					overlap += 1
					break
		return overlap
		
	#Embedding Range
	def er_test(self, embedding):
		up_count = 0 #Number of classes that have value above threshold 1
		down_count = 0 #Number of classes that have value below threshold 2
		diff_values = []
		
		for r, e in embedding.items():
			t0 = False
			t1 = False
			max_v = 0
			min_v = 1
			for i in e:
				if i > self.er_up:
					t0 = True
				elif i < self.er_down:
					t1 = True
				if i > max_v:
					max_v = i
				if i < min_v:
					min_v = i

			diff_values.append(max_v-min_v)

			if t0 or t1:
				up_count += t0 #Number of concepts with embeddings that have an index above the threshold
				down_count += t1 #Number of concepts with embeddings that have an index below the threshold

		return  up_count/len(embedding), down_count/len(embedding), sum(diff_values)/len(embedding)


		
	#Subsumption
	def s_test(self, embedding):
		violations = []
		for iri in self.subsumption_sample:
			parent = self.oh.get_parent(iri)
			e_p = embedding[parent]
			e_c = embedding[iri]
			violation_count = 0
			for i in range(len(e_c)):
				if e_c[i] > e_p[i]:
					violation_count += 1
			violations.append(violation_count/len(e_c))

		return sum(violations)/len(violations)
		
	def gen_s_samples(self, n, concept_list):
		self.subsumption_sample = []
		if n < 1:
			return 0

		key_list = concept_list[self.key_offset:].copy()
		if self.seed != -1:
			random.seed(self.seed)
		random.shuffle(key_list)
		
		if len(key_list) < n:
			n = len(key_list)

		count = 0
		for iri in key_list:
			parent = self.oh.get_parent(iri)
			if (parent == 'owl:Thing') or parent == "":
				continue
			self.subsumption_sample.append(iri)
			count += 1
			if count >= n:
				break
		return count
		
		
	#Random walk
	def rw_test(self, embedding, sim_m):
		if self.random_walk_limit < 1:
			return [], []
		
		sim_seperation_up =[[] for i in range(self.random_walk_limit+1)]
		sim_seperation_up[0].append(1.0)
		
		sim_seperation_down = [[] for i in range(self.random_walk_limit+1)]
		sim_seperation_down[0].append(1.0)

		if self.seed != -1:
			random.seed(self.seed)
		for iri in self.random_walk_sample:
			#Loop up
			up_walk = self.oh.random_walk_up(iri, self.random_walk_limit)
			for x in range(len(up_walk)):
				sim_seperation_up[x+1].append(self.fl.sim_single(embedding[iri], embedding[up_walk[x]], sim_m))
	
			#Loop down
			down_walk = self.oh.random_walk_down(iri, self.random_walk_limit)
			for x in range(len(down_walk)):
				sim_seperation_down[x+1].append(self.fl.sim_single(embedding[iri], embedding[down_walk[x]], sim_m))

		#Average sim drop
		#for i in range(len(sim_seperation_up)-1):
		#	sim_seperation_up[i+1] = sum(sim_seperation_up[i+1])/(len(sim_seperation_up[i+1])+1e-10
		#for i in range(len(sim_seperation_down)-1):
		#	sim_seperation_down[i+1] = sum(sim_seperation_down[i+1])/(len(sim_seperation_down[i+1])+1e-10

		return sim_seperation_up, sim_seperation_down

	def walk_test(self, embedding, sim_m):
		if self.random_walk_limit < 1 or self.random_walk_batch < 1:
			return []

		walk_result =[[] for i in range(self.random_walk_limit+1)]
		walk_result[0].append(1.0)
		
		if self.seed != -1:
			random.seed(self.seed)
		#For each iri in sample
		for iri in self.random_walk_sample:
			walk_item = self.oh.full_walk(iri, self.random_walk_limit, self.random_walk_batch)
			#For each step in the walk
			for x in range(len(walk_item)):
				#For each possible item at that step
				for y in range(len(walk_item[x])):
					#The sim to that item appended to the list of values for each step
					walk_result[x+1].append(self.fl.sim_single(embedding[iri], embedding[walk_item[x][y]], sim_m))
		
		return walk_result
	
	def gen_rw_samples(self, n, concept_list):
		self.random_walk_sample = []
		if n < 1:
			return 0
			
		key_list = concept_list[self.key_offset:].copy()
		if self.seed != -1:
			random.seed(self.seed)
		random.shuffle(key_list)

		if len(key_list) < n:
			n = len(key_list)

		self.random_walk_sample = key_list[:n].copy()
		return n

	
	#Union
	def u_test(self, embedding, t_norm, sim_m):
		sim = []
		mrr = []
		hit = []
		n_rank = []
		ranks = []
		for iri in self.union_sample:
			children = self.oh.get_children(iri)
			e_p = embedding[iri]
			e_u = embedding[children[0]]
			for child in children[1:]:
				e_u = self.fl.fuzzy_or(e_u, embedding[child], t_norm) #Union children

			scores = self.fl.sim(e_u, embedding, sim_m)
			sorted_result = sorted(scores, key=lambda d: d["score"], reverse=True)
			rank, score = self.get_rank_score(iri, sorted_result)
			ranks.append(rank)
			
			sim.append(score)
			mrr.append(1/rank)
			if rank <= self.k:
				hit.append(1)
			else:
				hit.append(0)
			n_rank.append(rank/len(sorted_result))
		
		return sim, mrr, hit, n_rank, ranks
		
	def gen_u_samples(self, n, concept_list):
		self.union_sample = []
		if n < 1:
			return 0
			
		key_list = concept_list[self.key_offset:].copy()
		if self.seed != -1:
			random.seed(self.seed)
		random.shuffle(key_list)

		if len(key_list) < n:
			n = len(key_list)

		count = 0
		for iri in key_list:
			if iri == 'owl:Thing':
				continue
			children = self.oh.get_children(iri)
			if len(children) < 2 or len(children) >= self.max_children:
				  continue
			self.union_sample.append(iri)
			count += 1
			if count >= n:
				break
		return count


	#Intesection
	def i_test(self, embedding, t_norm, sim_m):
		sim = []
		mrr = []
		hit = []
		n_rank = []
		ranks = []
		for iri in self.intersection_sample:
			p_pair = self.oh.intersection_candidate(iri)
			e_u = self.fl.fuzzy_and(embedding[p_pair[0]], embedding[p_pair[1]], t_norm)

			scores = self.fl.sim(e_u, embedding, sim_m)		
			sorted_result = sorted(scores, key=lambda d: d["score"], reverse=True)
			rank, score = self.get_rank_score(iri, sorted_result)
			ranks.append(rank)

			sim.append(score)
			mrr.append(1/rank)
			if rank <= self.k:
				hit.append(1)
			else:
				hit.append(0)
			n_rank.append(rank/len(sorted_result))
		
		return sim, mrr, hit, n_rank, ranks
		
	def gen_i_samples(self, n, concept_list):
		self.intersection_sample = []
		if n < 1:
			return 0
			
		key_list = concept_list[self.key_offset:].copy()
		if self.seed != -1:
			random.seed(self.seed)
		random.shuffle(key_list)

		if len(key_list) < n:
			n = len(key_list)

		count = 0
		for iri in key_list:
			possible_pair = self.oh.intersection_candidate(iri)
			if possible_pair == []:
				continue
			self.intersection_sample.append(iri)
			count += 1
			if count >= n:
				break
		return count
		
		
	#Disjoint
	def d_test(self, embedding, t_norm, sim_m):
		sim = []
		mrr = []
		hit = []
		n_rank = []
		ranks_l = []
		ranks_r = []
		for pair in self.disjoint_sample:
			d_intersection = self.fl.fuzzy_and(embedding[pair[0]], embedding[pair[1]], t_norm)

			scores = self.fl.sim(d_intersection, embedding, sim_m)		
			sim.append(sum(item['score'] for item in scores)/len(scores))
			
			sorted_result = sorted(scores, key=lambda d: d["score"], reverse=True)
			
			rank_l, _ = self.get_rank_score(pair[0], sorted_result)
			rank_r, _ = self.get_rank_score(pair[1], sorted_result)

			ranks_l.append(rank_l)
			ranks_r.append(rank_r)

			hit.append(((rank_l <= self.k)+(rank_r <= self.k))/2)

		return sim, hit, ranks_l, ranks_r

	#Uniquenss determines if there are restrictions on how often a concept can be sampled
	#0 no restriction
	#1 left side can only occour once 
	#2 left and right side can only occour once
	#def gen_d_samples(self, n, concept_list, uniqueness=0):
	#	self.disjoint_sample = []
	#	if n < 1:
	#		return 0

	#	key_list = concept_list[self.key_offset:].copy()
	#	if self.seed != -1:
	#		random.seed(self.seed)
	#	random.shuffle(key_list)

	#	black_list = []

	#	count = 0
	#	for x in range(len(key_list)-1):
	#		for y in range (x+1, len(key_list)):
	#			if uniqueness > 0 and key_list[x] in black_list:
	#				break
	#			if uniqueness == 2 and key_list[y] in black_list:
	#				continue
	#			if self.oh.is_disjoint(key_list[x], key_list[y]):
	#				self.disjoint_sample.append((key_list[x], key_list[y],))
					
	#				if uniqueness > 0:
	#					black_list.append(key_list[x])
	#				if uniqueness == 0:
	#					black_list.append(key_list[y])
					
	#				count += 1
	#				if count >= n:
	#					break
	#		if count >= n:
	#			break
		
	#	return count

	def gen_d_samples(self, n, concept_list, uniqueness=0):
		self.disjoint_sample = []
		if n < 1:
			return 0

		key_list = concept_list[self.key_offset:].copy()
		if self.seed != -1:
			random.seed(self.seed)
		random.shuffle(key_list)

		black_list = []

		count = 0
		for iri in key_list:
			if iri == "owl:Thing":
				continue
			children = self.oh.get_children(iri)
			if len(children) < 2 or len(children) >= self.max_children:
				continue
			
			for x in range(len(children) - 1):
				for y in range(x+1, len(children)):
					if uniqueness > 0 and key_list[x] in black_list:
						break
					if uniqueness == 2 and key_list[y] in black_list:
						continue
					if self.oh.is_disjoint(key_list[x], key_list[y]):
						self.disjoint_sample.append((key_list[x], key_list[y],))
					
					if uniqueness > 0:
						black_list.append(key_list[x])
					if uniqueness == 0:
						black_list.append(key_list[y])
					
					count += 1
					if count >= n:
						break
				if count >= n:
					break
			if count >= n:
				break
		
		return count

		
	#Reverse step
	def rs_test(self, embedding, t_norm, sim_m, fullness=True):
		sim = []
		overlap = []
		if fullness == False and self.seed != -1:
			random.seed(self.seed)
		
		for iri in self.reverse_step_sample:
			children = self.oh.get_children(iri)
			e_p = embedding[iri]

			if fullness:
				for i in range(len(children)):
					l_side = self.fl.fuzzy_and(self.fl.fuzzy_not(embedding[children[i]]), e_p, t_norm)
					r_side = [0.0]*len(l_side)
					for o_c in children[:i]+children[i+1:]:
						r_side = self.fl.fuzzy_or(r_side, embedding[o_c], t_norm)

					scores_l = self.fl.sim(l_side, embedding, sim_m)
					sorted_result_l = sorted(scores_l, key=lambda d: d["score"], reverse=True)[:self.k]

					scores_r = self.fl.sim(r_side, embedding, sim_m)
					sorted_result_r = sorted(scores_r, key=lambda d: d["score"], reverse=True)[:self.k]

					sim.append(self.fl.sim_single(l_side, r_side, sim_m))

					overlap.append(self.calc_overlap(sorted_result_l, sorted_result_r)/self.k)
			
			else:
				i = random.randint(0, len(children)-1)
				l_side = self.fl.fuzzy_and(self.fl.fuzzy_not(embedding[children[i]]), e_p, t_norm)
				r_side = [0.0]*len(l_side)
				for o_c in children[:i]+children[i+1:]:
					r_side = self.fl.fuzzy_or(r_side, embedding[o_c], t_norm)

				scores_l = self.fl.sim(l_side, embedding, sim_m)
				sorted_result_l = sorted(scores_l, key=lambda d: d["score"], reverse=True)[:self.k]

				scores_r = self.fl.sim(r_side, embedding, sim_m)
				sorted_result_r = sorted(scores_r, key=lambda d: d["score"], reverse=True)[:self.k]

				sim.append(self.fl.sim_single(l_side, r_side, sim_m))

				overlap.append(self.calc_overlap(sorted_result_l, sorted_result_r)/self.k)
		
		return sim, overlap

	#Reverse step alt
	def rs_test_alt(self, embedding, t_norm, sim_m, fullness=True):
		sim = []
		overlap = []
		if fullness == False and self.seed != -1:
			random.seed(self.seed)
		
		for iri in self.reverse_step_sample:
			children = self.oh.get_children(iri)
			e_p = embedding[iri]

			if fullness:
				for i in range(len(children)):
					l_side = self.fl.fuzzy_and(self.fl.fuzzy_not(embedding[children[i]]), e_p, t_norm)
					r_side = [0.0]*len(l_side)
					for o_c in children[:i]+children[i+1:]:
						r_side = self.fl.fuzzy_or(r_side, embedding[o_c], t_norm)

					scores_l = self.fl.sim(l_side, embedding, sim_m)
					sorted_result_l = sorted(scores_l, key=lambda d: d["score"], reverse=True)[:self.k]

					scores_r = self.fl.sim(r_side, embedding, sim_m)
					sorted_result_r = sorted(scores_r, key=lambda d: d["score"], reverse=True)[:self.k]

					sim.append(self.fl.sim_single(l_side, r_side, sim_m))
					
					overlap.append((sorted_result_l, sorted_result_r,))
					#overlap.append(self.calc_overlap(sorted_result_l, sorted_result_r)/self.k)
			
			else:
				i = random.randint(0, len(children)-1)
				l_side = self.fl.fuzzy_and(self.fl.fuzzy_not(embedding[children[i]]), e_p, t_norm)
				r_side = [0.0]*len(l_side)
				for o_c in children[:i]+children[i+1:]:
					r_side = self.fl.fuzzy_or(r_side, embedding[o_c], t_norm)

				scores_l = self.fl.sim(l_side, embedding, sim_m)
				sorted_result_l = sorted(scores_l, key=lambda d: d["score"], reverse=True)[:self.k]

				scores_r = self.fl.sim(r_side, embedding, sim_m)
				sorted_result_r = sorted(scores_r, key=lambda d: d["score"], reverse=True)[:self.k]

				sim.append(self.fl.sim_single(l_side, r_side, sim_m))

				overlap.append((sorted_result_l, sorted_result_r,))
				#overlap.append(self.calc_overlap(sorted_result_l, sorted_result_r)/self.k)
		
		return sim, overlap
		
	def gen_rs_samples(self, n, concept_list,):
		self.reverse_step_sample = []
		if n < 1:
			return
			
		key_list = concept_list[self.key_offset:].copy()
		if self.seed != -1:
			random.seed(self.seed)
		random.shuffle(key_list)

		if len(key_list) < n:
			n = len(key_list)

		count = 0
		for iri in key_list:
			if iri == 'owl:Thing':
				continue
			children = self.oh.get_children(iri)
			if len(children) < 2 or len(children) >= self.max_children:
				  continue
			self.reverse_step_sample.append(iri)
			count += 1
			if count >= n:
				break


		
	
	def run_all_tests(self):
		results = {}

		
		
		concept_list = []
		with open(f'{self.embedding_paths[0]}', mode='r') as file:
			csvFile = csv.reader(file)
			for lines in csvFile:
				concept_list.append(lines[0])
				
		del concept_list[0]
		
		#Setup samples:
		self.gen_s_samples(self.subsumption_ss, concept_list)

		self.gen_rw_samples(self.random_walk_ss, concept_list)

		self.gen_u_samples(self.union_ss, concept_list)

		self.gen_i_samples(self.intersection_ss, concept_list)

		self.gen_d_samples(self.disjoint_ss, concept_list)

		self.gen_rs_samples(self.reverse_step_ss, concept_list)
		
		for emb_path in self.embedding_paths:
			print(f'Running Tests on: {emb_path}')
			ranger = tqdm(range(7*len(self.emb_sizes)+5*len(self.sim_measures)+4*len(self.tnorm_types)))
			
			#Load the embedding file	
			master_embedding = {}
			with open(f'{emb_path}', mode='r') as file:
				csvFile = csv.reader(file)
				for lines in csvFile:
					master_embedding[lines[0]] = [float(i) for i in lines[1:]]
			del master_embedding['iri']
						
			#Setup results
			e_name = emb_path.split('/')[-1]
			results[e_name] = {}
			results[e_name]['size_tests'] = {}
			results[e_name]['size_tests']['embedding_range'] = [] #(0.0, 0.0, 0.0)
			results[e_name]['size_tests']['subsumption'] = [] #Not effected by tnorm or sim measure
			results[e_name]['size_tests']['random_walk_test'] = []
			results[e_name]['size_tests']['union'] = []
			results[e_name]['size_tests']['intersection'] = []
			results[e_name]['size_tests']['disjoint'] = []
			results[e_name]['size_tests']['reverse_step'] = []

			results[e_name]['sim_tests'] = {}
			results[e_name]['sim_tests']['random_walk_test'] = [] #Not effected by tnorm
			results[e_name]['sim_tests']['union'] = []
			results[e_name]['sim_tests']['intersection'] = []
			results[e_name]['sim_tests']['disjoint'] = []
			results[e_name]['sim_tests']['reverse_step'] = []

			results[e_name]['tnorm_tests'] = {}
			results[e_name]['tnorm_tests']['union'] = []
			results[e_name]['tnorm_tests']['intersection'] = []
			results[e_name]['tnorm_tests']['disjoint'] = []
			results[e_name]['tnorm_tests']['reverse_step'] = []

			print("Embedding Size Tests")
			#Tests on embedding size

			e_max_length = len(list(master_embedding.values())[0])
			
			for e_size in self.emb_sizes:
				if e_max_length < e_size:
					continue
				
				embedding = {}
				for key in master_embedding.keys():
					embedding[key] = master_embedding[key][:e_size]

				u, l, r = self.er_test(embedding)
				results[e_name]['size_tests']['embedding_range'].append({"size":e_size, "above_threshold":u, "below_threshold":l, "range":r})
				ranger.update(1)
				
				if len(self.subsumption_sample) > 0:
					results[e_name]['size_tests']['subsumption'].append({"size":e_size, "violation_rate": self.s_test(embedding)})
				ranger.update(1)
					
				if len(self.random_walk_sample) > 0:
					walk_up, walk_down = self.rw_test(embedding, self.sim_default)
					results[e_name]['size_tests']['random_walk_test'].append({"size":e_size, "walk_up":walk_up, "walk_down":walk_down})
				ranger.update(1)
				
				if len(self.union_sample) > 0:
					sim, mrr, hit, n_rank, rank = self.u_test(embedding, self.tnorm_default, self.sim_default)
					results[e_name]['size_tests']['union'].append({"size":e_size, "sim":sim, "mrr":mrr, "hit":hit, "n_rank":n_rank, "rank":rank})
				ranger.update(1)
				
				if len(self.intersection_sample) > 0:
					sim, mrr, hit, n_rank, rank = self.i_test(embedding, self.tnorm_default, self.sim_default)
					results[e_name]['size_tests']['intersection'].append({"size":e_size, "sim":sim, "mrr":mrr, "hit":hit, "n_rank":n_rank, "rank":rank})
				ranger.update(1)
				
				if len(self.disjoint_sample) > 0:
					sim, overlap, rank_l, rank_r = self.d_test(embedding, self.tnorm_default, self.sim_default)
					results[e_name]['size_tests']['disjoint'].append({"size":e_size, "sim":sim, "overlap":overlap, "rank_l":rank_l, "rank_r":rank_r})
				ranger.update(1)
				
				if len(self.reverse_step_sample) > 0:
					sim, overlap = self.rs_test(embedding, self.tnorm_default, self.sim_default)
					results[e_name]['size_tests']['reverse_step'].append({"size":e_size, "sim":sim, "overlap":overlap})
				ranger.update(1)
			
			#Default size embedding
			embedding = {}
			for key in master_embedding.keys():
				embedding[key] = master_embedding[key][:self.emb_default]


			print("Sim Function Tests")
			#Tests on sim functions
			for sm in self.sim_measures:
				if len(self.random_walk_sample) > 0:
					walk_up, walk_down = self.rw_test(embedding, sm)
					results[e_name]['sim_tests']['random_walk_test'].append({"sim_m":sm, "walk_up":walk_up, "walk_down":walk_down})
				ranger.update(1)
				
				if len(self.union_sample) > 0:
					sim, mrr, hit, n_rank, rank = self.u_test(embedding, self.tnorm_default, sm)
					results[e_name]['sim_tests']['union'].append({"sim_m":sm, "sim":sim, "mrr":mrr, "hit":hit, "n_rank":n_rank, "rank":rank})
				ranger.update(1)
				
				if len(self.intersection_sample) > 0:
					sim, mrr, hit, n_rank, rank = self.i_test(embedding, self.tnorm_default, sm)
					results[e_name]['sim_tests']['intersection'].append({"sim_m":sm, "sim":sim, "mrr":mrr, "hit":hit, "n_rank":n_rank, "rank":rank})
				ranger.update(1)
				
				if len(self.disjoint_sample) > 0:
					sim, overlap, rank_l, rank_r = self.d_test(embedding, self.tnorm_default, sm)
					results[e_name]['sim_tests']['disjoint'].append({"sim_m":sm, "sim":sim, "overlap":overlap, "rank_l":rank_l, "rank_r":rank_r})
				ranger.update(1)
				
				if len(self.reverse_step_sample) > 0:
					sim, overlap = self.rs_test(embedding, self.tnorm_default, sm)
					results[e_name]['sim_tests']['reverse_step'].append({"sim_m":sm, "sim":sim, "overlap":overlap})
				ranger.update(1)
				
			print("T-Norm Tests")
			#Tests on tnorm functions
			for tn in self.tnorm_types:
				if len(self.union_sample) > 0:
					sim, mrr, hit, n_rank, rank = self.u_test(embedding, tn, self.sim_default)
					results[e_name]['tnorm_tests']['union'].append({"tnorm":tn, "sim":sim, "mrr":mrr, "hit":hit, "n_rank":n_rank, "rank":rank})
				ranger.update(1)
				
				if len(self.intersection_sample) > 0:
					sim, mrr, hit, n_rank, rank = self.i_test(embedding, tn, self.sim_default)
					results[e_name]['tnorm_tests']['intersection'].append({"tnorm":tn, "sim":sim, "mrr":mrr, "hit":hit, "n_rank":n_rank, "rank":rank})
				ranger.update(1)
				
				if len(self.disjoint_sample) > 0:
					sim, overlap, rank_l, rank_r = self.d_test(embedding, tn, self.sim_default)
					results[e_name]['tnorm_tests']['disjoint'].append({"tnorm":tn, "sim":sim, "overlap":overlap, "rank_l":rank_l, "rank_r":rank_r})
				ranger.update(1)
				
				if len(self.reverse_step_sample) > 0:
					sim, overlap = self.rs_test(embedding, tn, self.sim_default)
					results[e_name]['tnorm_tests']['reverse_step'].append({"tnorm":tn, "sim":sim, "overlap":overlap})
				ranger.update(1)
			ranger.close()
				
		
		return results



_ = '''
{
	sample_sizes = {}
	embedding_name: {
		embedding_size_tests: {
			embedding_range: [(emb_size, u, d, r)]
			union_test: [(emb_size,  sim, mrr, hit@k, normalized_rank)],
			intersection_test: [(emb_size,  sim, mrr, hit@k, normalized_rank)],
			subsumption_test: [(emb_size, violation_rate)]
			disjoint_test: [(emb_size, avg_sim, Overlap@k)]
			reverse_step_test: [(emb_size, Overlap@k)]
			random_walk_test: [(emb_size, [], [])]
		}
		tnorm_type_tests: {

		}
		sim_measure_tests: {
		
		}	
	}
	
}
'''