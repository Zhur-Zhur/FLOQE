# -------------------------------------------------------------------------------
# NAME:    Fuzzy Logic
# PURPOSE: Functions to perform fuzzy logic and calculate sim
# CREATOR: Vladimir Zhurov
# -------------------------------------------------------------------------------

import simsimd
import numpy as np
from tqdm.notebook import tqdm

#Calculate the similarity of embeddings
def sim_single(emb1, emb2, sim_measure, normalize=True):
	a1 = np.array(emb1, dtype=np.float16)
	b1 = np.array(emb2, dtype=np.float16)
	match sim_measure:
		case "cosine":
			return 1-simsimd.cosine(a1, b1)
		case "e_distance":
			if normalize:
				return simsimd.euclidean(a1, b1)/(len(a1)**(0.5))
			return simsimd.euclidean(a1, b1)
		case "dot":
			return simsimd.dot(a1, b1)/len(emb1) # Keep values between 0 and 1 (no negetive memberships,thus no negative dot products)
		case _:
			raise Exception("Unknown similarity measure")
	return 0.0

def sim(target, embedding, sim_measure, log=False, normalize=True):
	results = []
	
	ranger = None
	if log:
		ranger = tqdm(total=(len(embedding.items())))

	dist = 0.0
	max_dist = 0.0 #For normalized e_distance
	if sim_measure == "cosine" or sim_measure == "dot":
		for iri, emb in embedding.items():
			dist = sim_single(target, emb, sim_measure)
			results.append({"iri":iri, "score":dist})
			if log:
				ranger.update(1)
	elif sim_measure == "e_distance":
		max_dist = 1
		if normalize:
			max_dist = len(target)**(0.5) #Max distance is from [0,0, ..., 0] to [1,1, ..., 1]
		
		for iri, emb in embedding.items():
			dist = sim_single(target, emb, sim_measure)
			if normalize:
				dist = 1-(dist/max_dist)
			else:
				dist = (-1)*dist
			results.append({"iri":iri, "score":dist})
			if log:
				ranger.update(1)
	else:
		raise Exception("Unknown similarity measure")

	if log:
		ranger.close()
	return results
			
#Transform embeddings with fuzzy operators	
def fuzzy_and(emb1, emb2, t_norm):
	result = [0]*len(emb1)
	match t_norm:
		case "product":
			for i in range(len(result)):
				result[i] = emb1[i]*emb2[i]
		case "minmax":
			for i in range(len(result)):
				result[i] = min(emb1[i],emb2[i])
		case "luk":
			for i in range(len(result)):
				result[i] = max(0, emb1[i]+emb2[i]-1)
		case _:
			raise Exception(f"Unknown t-norm {t_norm} Error")
	return result
	
def fuzzy_or(emb1, emb2, t_norm):
	result = [0]*len(emb1)
	match t_norm:
		case "product":
			for i in range(len(result)):
				result[i] = emb1[i]+emb2[i]-emb1[i]*emb2[i]
		case "minmax":
			for i in range(len(result)):
				result[i] = max(emb1[i],emb2[i])
		case "luk":
			for i in range(len(result)):
				result[i] = min(emb1[i]+emb2[i],1)
		case _:
			raise Exception(f"Unknown t-norm {t_norm} Error")
	return result
					
def fuzzy_not(emb):
	result = [0]*len(emb)
	for i in range(len(emb)):
		result[i] = 1-emb[i]
	return result

def minmax_aggregation(embeddings):
	size_emb = len(embeddings[0])
	num_emb = len(embeddings)
	out = [0.0] * size_emb
	for i in range(size_emb):
		m_val = 0.0
		for j in range(num_emb):
			x = embeddings[j][i]
			if x >= 1.0:
				m_val = 1.0
				break
			if x > m_val:
				m_val = x
		out[i] = m_val
	return out

def product_aggregation(embeddings):
	size_emb = len(embeddings[0])
	num_emb = len(embeddings)
	out = [0.0] * size_emb
	for i in range(size_emb):
		comp = 1.0
		for j in range(num_emb):
			x = embeddings[j][i]
			if x >= 1.0:
				comp = 0.0
				break
			comp *= (1.0 - x)
			if comp == 0.0:
				break
		out[i] = 1.0 - comp	
	return out

def luk_aggregation(embeddings):
	size_emb = len(embeddings[0])
	num_emb = len(embeddings)
	out = [0.0] * size_emb
	for i in range(size_emb):
		s = 0.0
		for j in range(num_emb):
			s += embeddings[j][i]
			if s >= 1.0:
				s = 1.0
				break
		out[i] = s
	return out	

def query_and(items, embedding, t_norm):
	if len(items) < 1:
		raise Exception("Query Syntax Error: Empty Terms")

	result = None

	for item in items:
		tmp_result = None
		
		if type(item) != str and item.get("type", None) == "q":
			match item["condition"]:
				case "and":
					tmp_result = query_and(item["terms"], embedding, t_norm)
				case "or":
					tmp_result = query_or(item["terms"], embedding, t_norm)
				case "not":
					tmp_result = query_not(item["terms"], embedding, t_norm)
				case _:
					raise Exception(f"Query Syntax Error: Unknown condition - {item["condition"]}")
		else:
			tmp_result = embedding[item]

		if result == None:
			result = tmp_result.copy()
		else:
			result = fuzzy_and(result, tmp_result, t_norm)
	return result

def query_or(items, embedding, t_norm):
	if len(items) < 1:
		raise Exception("Query Syntax Error: Empty Terms")

	result = None

	for item in items:
		tmp_result = None
		
		if type(item) != str and item.get("type", None) == "q":
			match item["condition"]:
				case "and":
					tmp_result = query_and(item["terms"], embedding, t_norm)
				case "or":
					tmp_result = query_or(item["terms"], embedding, t_norm)
				case "not":
					tmp_result = query_not(item["terms"], embedding, t_norm)
				case _:
					raise Exception(f"Query Syntax Error: Unknown condition - {item["condition"]}")
		else:
			tmp_result = embedding[item]

		if result == None:
			result = tmp_result.copy()
		else:
			result = fuzzy_or(result, tmp_result, t_norm)
	return result

def query_not(items, embedding, t_norm):
	if len(items) < 1:
		raise Exception("Query Syntax Error: Empty Terms")

	result = None

	for item in items:
		tmp_result = None
		
		if type(item) != str and item.get("type", None) == "q":
			match item["condition"]:
				case "and":
					tmp_result = query_and(item["terms"], embedding, t_norm)
				case "or":
					tmp_result = query_or(item["terms"], embedding, t_norm)
				case "not":
					tmp_result = query_not(item["terms"], embedding, t_norm)
				case _:
					raise Exception(f"Query Syntax Error: Unknown condition - {item["condition"]}")
		else:
			tmp_result = embedding[item]
			
		if result == None:
			result = tmp_result.copy()
		else:
			result = fuzzy_and(result, tmp_result, t_norm)

	return fuzzy_not(result)
			
def query(qry, embedding, t_norm):
	if qry["type"] != "q":
		raise Exception("Query Syntax Error: Expected query")
	
	match qry['condition']:
		case 'and':
			return query_and(qry['terms'], embedding, t_norm)
		case 'or':
			return query_or(qry['terms'], embedding, t_norm)
		case 'not':
			return query_not(qry['terms'], embedding, t_norm)
		case _:
			raise Exception(f"Query Syntax Error: Unknown condition - {qry["condition"]}")


_example_query = {
	"name": "The name",
	"type": "q",
	"condition": "and", #and, or, not
	"terms": [
		"<http://iri_0>",
		"<http://iri_1>",
		{
			"type": "q",
			"condition": "not",
			"terms": [
				"<http://iri_2>",
				"<http://iri_3>"
			]
			
		},
		"<http://iri_4>"
	],
	"expectation":{
		"<http://iri_5>" : {"rank": 1, "score_cs":1.0, "score_dp":1.0, "score_ed":1.0},
		"<http://iri_6>" : {"rank": 1, "score_cs":1.0, "score_dp":1.0, "score_ed":1.0},
	}
}
