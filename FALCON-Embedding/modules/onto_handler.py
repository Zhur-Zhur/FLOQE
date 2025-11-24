# -------------------------------------------------------------------------------
# NAME:    Ontology handler
# PURPOSE: Parse an ontology and create the information needed for FALCON models
# CREATOR: Vladimir Zhurov
# -------------------------------------------------------------------------------

from owlready2 import *
import sqlite3
import json
import simsimd
import pickle
import numpy as np
import re
import warnings
import time
import random

class Ontology_Handler:
	def __init__(self, onto_location, world_location):
		self.onto_ROOT=owl.Thing
		self.onto_location = onto_location
		try:
			os.makedirs(onto_location)
		except FileExistsError:
			pass
		self.world_location = world_location
		try:
			os.makedirs(world_location)
		except FileExistsError:
			pass
		self.onto = None
		self.conn = None
	
	def _create_world(self):
		try:
			default_world.set_backend(filename = f'{self.world_location}/{self.onto.name}.db')
			default_world.save()
			time.sleep(0.5) 
		except:
			pass
			
	def _end_connection(self):
		try:
			self.conn.close()
		except:
			print('DB Closing Error')
			
	def _create_connection(self):
		self._end_connection()
		try:
			self.conn = sqlite3.connect(f'{self.world_location}/{self.onto.name}.db', check_same_thread=False)
		except:
			print('DB Connection Error')
	
	def __del__(self):
		self._end_connection()
	
	def set_onto(self, onto_name, tbox_location, root_override=""):
		self.max_depth = None
		self.onto_name = onto_name
		self.tbox_file = tbox_location
		self.onto = get_ontology(f'{self.onto_location}/{onto_name}').load()
		self._create_world()
		self._create_connection()
		self.sub_prop_id = None #self._get_id("http://www.w3.org/2000/01/rdf-schema#subPropertyOf")
		self.property_dict = {}
		if root_override != "":
			self.onto_ROOT = IRIS[onto_ROOT]
		elif self.onto_name == "hp.owl":
			self.onto_ROOT = IRIS["http://purl.obolibrary.org/obo/HP_0000001"]
		elif self.onto_name == "ido.rdf":
			self.onto_ROOT = IRIS["http://purl.obolibrary.org/obo/BFO_0000001"]
		elif self.onto_name == "po.owl":
			self.onto_ROOT = IRIS["http://purl.obolibrary.org/obo/NCBITaxon_1"]
		#self._setup_depths()

	def get_max_depth(self):
		if self.max_depth == None:
			cur = self.conn.cursor()
			cur.execute("SELECT MAX(depth) FROM depths")
			result = cur.fetchone()[0]
			self.max_depth = result
			cur.close()
		return self.max_depth

	def _get_depth(self, id):
		cur = self.conn.cursor()
		cur.execute("SELECT depth FROM depths WHERE storid=?",(id,))
		try: 
			result = cur.fetchone()[0]
		except: result = 0
		
		cur.close()
		
		return result
	
	def get_depth(self, iri):
		return self._get_depth(IRIS[iri].storid)
	
	def _rec_depth(self, item, depth):
		#if depth >= 17: return 0
		self.max_depth = self.max_depth if self.max_depth > depth else depth
				
		cur = self.conn.cursor()
		#emb_info = cur.execute("SELECT emb_tree FROM embeddings WHERE storid=?", (item.storid,))
		#csum = sum(json.loads(emb_info.fetchone()[0]))-1
		cur.close()
		
		for child in list(item.subclasses()):
			if child.deprecated:
				continue
			elif self.onto_name == "hp.owl" and not str(child.iri).startswith("http://purl.obolibrary.org/obo/HP_"):
				continue
			else:
				self._rec_depth(child, depth+1)		
			
				
		print(f'{depth} {item.storid} {0}')
		
		try:
			cur = self.conn.cursor()
			cur.execute("INSERT INTO depths (storid, depth, csum) VALUES (?,?,?)", (item.storid, depth, 0,))
			self.conn.commit()
			cur.close()
		except:
			print(f'Duplicate ID {item.label} {item.storid}')
			c_depth = self._get_depth(item.storid)
			if depth < c_depth:
				cur = self.conn.cursor()
				cur.execute("UPDATE depths SET depth=? WHERE storid=?", (depth, item.storid, ))
				self.conn.commit()
				cur.close()
	
	def _setup_depths(self):
		cur = self.conn.cursor()
		try:
			cur.execute("SELECT MAX(depth) FROM depths")
			try: 
				result = cur.fetchone()[0]
				self.max_depth = result
				cur.close()
				return
			except: result = None
		except:
			pass
		cur.execute("CREATE TABLE IF NOT EXISTS depths (storid integer PRIMARY KEY, depth integer NOT NULL, csum NOT NULL);")
		self.conn.commit()
		cur.close()
		
		self.max_depth = 0
		self._rec_depth(self.onto_ROOT, 0)
		
		print(f'Max Depth = {self.max_depth}')

	def extract_tbox_unknown(self):
		outliers = ['ObjectOneOf', 'ObjectHasSelf', 'ObjectHasValue', 'ObjectMinCardinality', 'ObjectExactCardinality']
		tbox = []
		with open(self.onto_location +'/'+self.tbox_file) as f:
			for line in f:
				line = line.strip('\n')
				flag = 0
				for outlier in outliers:
					if outlier in line:
						flag = 1
						break
				if flag == 0:
					tbox.append(line)
		return tbox
	
	def extract_tbox_pizza(self):
		outliers = ['ObjectOneOf', 'ObjectHasValue', 'ObjectMinCardinality']
		tbox = []
		with open(self.onto_location +'/'+self.tbox_file) as f:
			for line in f:
				line = line.strip('\n')
				flag = 0
				for outlier in outliers:
					if outlier in line:
						flag = 1
						break
				if flag == 0:
					tbox.append(line)
		return tbox

	def extract_tbox_hp(self):
		outliers = ['ObjectOneOf', 'ObjectHasSelf', 'ObjectHasValue', 'ObjectMinCardinality', 'ObjectExactCardinality']
		tbox = []
		with open(self.onto_location +'/'+self.tbox_file) as f:
			for line in f:
				line = line.strip('\n')
				flag = 0
				for outlier in outliers:
					if outlier in line:
						flag = 1
						break
				if flag == 0:
					tbox.append(line)
		return tbox
	
	def get_class_list(self):
		classes = ["owl:Thing"]
		
		if self.onto_name == "hp.owl":
			valid_prefix = ("http://purl.obolibrary.org/obo/HP_",)
		elif self.onto_name == "po.owl":
			valid_prefix = ("http://purl.obolibrary.org/obo/BFO_", "http://purl.obolibrary.org/obo/PO_", "http://purl.obolibrary.org/obo/NCBITaxon_", "http://purl.obolibrary.org/obo/PATO_", "http://purl.obolibrary.org/obo/OBI_", "http://purl.obolibrary.org/obo/GO_", "http://purl.obolibrary.org/obo/UBERON_",)
			classes = []
		else:
			valid_prefix = ("",)
			
		
		check_list = list(owl.Thing.subclasses())
		while len(check_list) > 0:
			c = check_list.pop()
			check_list += c.subclasses()
			if not c.deprecated and str(c.iri).startswith(valid_prefix):
				classes.append(f'<{c.iri}>')

		classes = list(set(classes))
		return classes
		
		#classes = []
		#if self.onto_name == "hp.owl":
		#	for c in self.onto.classes():
		#		if not c.deprecated and str(c.iri).startswith("http://purl.obolibrary.org/obo/HP_"):
		#			classes.append(f'<{c.iri}>')
		#elif self.onto_name == "po.owl":
		#	valid_prefix = ("http://purl.obolibrary.org/obo/BFO_", "http://purl.obolibrary.org/obo/PO_", "http://purl.obolibrary.org/obo/NCBITaxon_", "http://purl.obolibrary.org/obo/PATO_", "http://purl.obolibrary.org/obo/OBI_", "http://purl.obolibrary.org/obo/GO_", "http://purl.obolibrary.org/obo/UBERON_",)
		#	for c in self.onto.classes():
		#		if not c.deprecated and str(c.iri).startswith(valid_prefix):
		#			classes.append(f'<{c.iri}>')
		#else:
		#	for c in self.onto.classes():
		#		classes.append(f'<{c.iri}>')
		#return classes
	
	def get_data(self):		
		tbox = [] #list of strings, each string is = 
		
		abox_ec = [] #List of "<instance> <class>" pairs
		abox_ee = [] #List of "<instance>" <?> "<instance>" items, likely to be empty for most ontologies in the medical setting
		
		c_dict = {} #Classes/concepts
		e_dict = {} #Instances/entities
		r_dict = {} #Properties/relationships
		
		if self.onto_name == "pizza.owl":
			tbox = self.extract_tbox_pizza()
			#abox_ee = [] for pizza
			
			id_c = 1
			id_i = len(list(self.onto.classes()))+1
			c_dict['owl:Thing'] = 0
			e_dict['owl:Thing_1'] = 0
			for c in self.onto.classes():
				c_dict['<'+c.iri+'>'] = id_c
				
				i_list = list(c.instances())
				if len(i_list) > 0:
					for i in i_list:
						e_dict['<'+i.iri+'>'] = id_i
						id_i = id_i+1
						abox_ec.append('<'+i.iri+'> <'+c.iri+'>')
				e_dict['<'+c.iri+'_1>'] = id_c #Don't skip country_1 maybe
				abox_ec.append('<'+c.iri+'_1> <'+c.iri+'>')
				id_c = id_c+1
			
			id = 0
			for p in self.onto.properties():
				#Make sure that range and domain are not empty or that they do not equal themselves
				if(p.range != p.domain):
					r_dict['<'+p.iri+'>'] = id
					id = id + 1
			
			
		elif self.onto_name == "po.owl":
			tbox = self.extract_tbox_unknown()

			id_c = 1
			id_i = len(list(self.onto.classes()))+1
			c_dict['owl:Thing'] = 0
			e_dict['owl:Thing_1'] = 0

			for c in self.onto.classes():
				c_dict['<'+c.iri+'>'] = id_c
				
				i_list = list(c.instances())
				if len(i_list) > 0:
					for i in i_list:
						e_dict['<'+i.iri+'>'] = id_i
						id_i = id_i+1
						abox_ec.append('<'+i.iri+'> <'+c.iri+'>')
				e_dict['<'+c.iri+'_1>'] = id_c
				abox_ec.append('<'+c.iri+'_1> <'+c.iri+'>')
				id_c = id_c+1
			
			id = 0
			for p in self.onto.properties():
				#if(p.range != p.domain):
				r_dict['<'+p.iri+'>'] = id
				id = id + 1
			
		elif self.onto_name == "hp.owl":
			tbox = self.extract_tbox_hp()
			#abox_ee = [] for hp, the test FALCON run has hp extended with another ontology creating entity entity relationships
			
			id_c = 1
			id_i = len(list(self.onto.classes()))+1
			c_dict['owl:Thing'] = 0
			e_dict['owl:Thing_1'] = 0

			#HP has classes of non-standard iri prefix
			
			for c in self.onto.classes():
				c_dict['<'+c.iri+'>'] = id_c
				
				i_list = list(c.instances())
				if len(i_list) > 0:
					for i in i_list:
						e_dict['<'+i.iri+'>'] = id_i
						id_i = id_i+1
						abox_ec.append('<'+i.iri+'> <'+c.iri+'>')
				e_dict['<'+c.iri+'_1>'] = id_c
				abox_ec.append('<'+c.iri+'_1> <'+c.iri+'>')
				id_c = id_c+1
			
			id = 0
			for p in self.onto.properties():
				#if(p.range != p.domain):
				r_dict['<'+p.iri+'>'] = id
				id = id + 1
					
		elif self.onto_name == "fma.owl":
			tbox = self.extract_tbox_unknown()

			id_c = 1
			id_i = len(list(self.onto.classes()))+1
			c_dict['owl:Thing'] = 0
			e_dict['owl:Thing_1'] = 0

			for c in self.onto.classes():
				c_dict['<'+c.iri+'>'] = id_c
				
				i_list = list(c.instances())
				if len(i_list) > 0:
					for i in i_list:
						e_dict['<'+i.iri+'>'] = id_i
						id_i = id_i+1
						abox_ec.append('<'+i.iri+'> <'+c.iri+'>')
				e_dict['<'+c.iri+'_1>'] = id_c #Don't skip country_1 maybe
				abox_ec.append('<'+c.iri+'_1> <'+c.iri+'>')
				id_c = id_c+1
			
			id = 0
			for p in self.onto.properties():
				#if(p.range != p.domain):
				r_dict['<'+p.iri+'>'] = id
				id = id + 1
		else:
			tbox = self.extract_tbox_unknown()
			#abox_ee = [] for unknown
			
			id_c = 1
			id_i = len(list(self.onto.classes()))+1

			#print(id_c, id_i)
			
			c_dict['owl:Thing'] = 0
			e_dict['owl:Thing_1'] = 0
			for c in self.onto.classes():
				c_dict['<'+c.iri+'>'] = id_c
				
				i_list = list(c.instances())
				if len(i_list) > 0:
					for i in i_list:
						if '<'+i.iri+'>' in e_dict.keys():
							continue						
						e_dict['<'+i.iri+'>'] = id_i
						id_i = id_i+1
						abox_ec.append('<'+i.iri+'> <'+c.iri+'>')
				e_dict['<'+c.iri+'_1>'] = id_c
				abox_ec.append('<'+c.iri+'_1> <'+c.iri+'>')
				id_c = id_c+1

			#print(id_c, id_i)
			
			id_p = 0
			for p in self.onto.properties():
				r_dict['<'+p.iri+'>'] = id_p
				id_p = id_p + 1
			
		return tbox, abox_ec, abox_ee, c_dict, e_dict, r_dict
	
	#For testing
	def gen_tree_membership(self, path):
		try:
			os.makedirs(f'{path}')
		except FileExistsError:
			pass

		embedding_dict = {}
		e_count = 0
		t_count = 0
		
		if self.onto_name == "pizza.owl":
			class_list = list(self.onto.classes())
			t_count = len(class_list)
			for c in class_list: 
				embedding_dict[f'<{c.iri}>'] = [0]*t_count
				
			index = 0
			
			for i in range(len(class_list)): 
				for parent in class_list[i].ancestors():
					if parent != owl.Thing:
						embedding_dict[f'<{parent.iri}>'][i] = 1

		elif self.onto_name == "hp.owl":
			for c in self.onto.classes():
				if not c.deprecated and str(c.iri).startswith("http://purl.obolibrary.org/obo/HP_"):
					t_count = t_count+1
			for c in self.onto.classes():
				if not c.deprecated and str(c.iri).startswith("http://purl.obolibrary.org/obo/HP_"):
					embedding_dict.update({c.iri: (e_count, c, [0]*t_count)})
					e_count = e_count+1
					
			index = 0
			for class_iri, class_entry in embedding_dict.items():
				for parent in class_entry[1].ancestors():
					if not parent.deprecated and str(parent.iri).startswith("http://purl.obolibrary.org/obo/HP_"):
						embedding_dict[parent.iri][2][class_entry[0]] = 1
				index = index + 1	
				#print(f"{index}/{e_count} {class_entry[1]}")
		elif self.onto_name == "fma.owl":
			raise Exception("TODO onto")
		elif self.onto_name == "po.owl":

			raise Exception("WIP")
		else:
			warnings.warn("Warning...........Unknown ontology")
			class_list = list(self.onto.classes())
			t_count = len(class_list)
			for c in class_list: 
				embedding_dict[f'<{c.iri}>'] = [0]*t_count
				
			index = 0
			
			for i in range(len(class_list)): 
				for parent in class_list[i].ancestors():
					if parent != owl.Thing:
						embedding_dict[f'<{parent.iri}>'][i] = 1
			
		
		#with open(f'{path}/tree_m.pkl', 'wb') as file:
		#	pickle.dump(embedding_dict, file)
		
		return embedding_dict

	def get_parent(self, iri):
		if iri == 'owl:Thing':
			return ""
		
		iri = iri[1:-1]
		parent_list = list(IRIS[iri].ancestors())
		
		#if self.onto_name == "po.owl":
			#valid_prefix = ("http://purl.obolibrary.org/obo/BFO_", "http://purl.obolibrary.org/obo/PO_", "http://purl.obolibrary.org/obo/NCBITaxon_", "http://purl.obolibrary.org/obo/PATO_", "http://purl.obolibrary.org/obo/OBI_", "http://purl.obolibrary.org/obo/GO_", "http://purl.obolibrary.org/obo/UBERON_",)
			#temp_list = []
			#for p in parent_list:
			#	if not p.deprecated and str(p.iri).startswith(valid_prefix):
			#		temp_list.append(p)
			#parent_list = temp_list
			
		
		if len(parent_list) < 1:
			return ""
		
		parent = parent_list[-1]
		
		if parent == owl.Thing:
			return "owl:Thing"

		return "<"+parent.iri+">"

	def get_children(self, iri):
		concept = owl.Thing
		if iri != 'owl:Thing':
			concept = IRIS[iri[1:-1]]

		children = []
		for child in concept.subclasses():
			children.append('<'+child.iri+'>')
		return children
		
	def is_disjoint(self, iri_0, iri_1):
		if iri_0 == 'owl:Thing' or iri_1 == 'owl:Thing':
			return False
		c_1 = IRIS[iri_0[1:-1]]
		c_2 = IRIS[iri_1[1:-1]]

		#Left check
		if c_2 in list(c_1.ancestors()):
			return False
		if c_1 in list(c_2.ancestors()):
			return False
		
		#Right check
		
		return True

	def intersection_candidate(self, iri):
		if iri == 'owl:Thing':
			return []
		c = IRIS[iri[1:-1]]
		candidates = ['<'+x.iri+'>' for x in c.is_a if not isinstance(x, Construct)]
		if len(candidates) >= 2:
			return candidates
		return []

	def random_walk_down(self, iri, max_distance):
		walk = []
		if max_distance <= 0:
			return walk
		if iri == 'owl:Thing':
			#return []
			current = self.onto_ROOT #Start at root instead
		else:
			current = IRIS[iri[1:-1]]

		while max_distance > 0:
			candidates = [x for x in current.subclasses() if current in x.is_a]
			if len(candidates) < 1:
				break
			current = random.choice(candidates)
			walk.append('<'+current.iri+'>')
			max_distance -= 1
		
		return walk
	
	def random_walk_up(self, iri, max_distance):
		walk = []
		if max_distance <= 0 or iri == 'owl:Thing':
			return walk

		current = IRIS[iri[1:-1]]
		
		while max_distance > 0:
			candidates = [x for x in current.is_a if not isinstance(x, Construct)]
			if len(candidates) < 1:
				break
			current = random.choice(candidates)
			if current == owl.Thing:
				#walk.append('owl:Thing')
				break
			else:
				walk.append('<'+current.iri+'>')
			max_distance -= 1
		
		return walk

	# of the form [[iri0, iri1, iri2], [iri3, iri4, iri5], []]
	
	def full_walk(self, iri, max_distance, batch_size):
		if max_distance < 1 or batch_size < 1 or iri == 'owl:Thing':
			return []

		walk = [[] for i in range(max_distance)]
	
		next_candidates = []
		next_candidates = next_candidates + list(IRIS[iri[1:-1]].subclasses()) + [x for x in IRIS[iri[1:-1]].is_a if not isinstance(x, Construct)]
		all_candidates = [iri[1:-1]]
		for c in list(IRIS[iri[1:-1]].subclasses()):
			all_candidates.append(c.iri)
		for p in [x for x in IRIS[iri[1:-1]].is_a if not isinstance(x, Construct)]:
			all_candidates.append(p.iri)
		
		for i in range(max_distance):
			if len(next_candidates) < 1:
				break

			n = min(batch_size, len(next_candidates))
			
			sample = random.sample(next_candidates, n)

			next_candidates = []
			for s in sample:
				for c in list(s.subclasses()):
					if c.iri not in all_candidates and c != owl.Thing:
						next_candidates.append(c)
						all_candidates.append(c.iri)
				for p in [x for x in s.is_a if not isinstance(x, Construct)]:
					if p.iri not in all_candidates and p != owl.Thing:
						next_candidates.append(p)
						all_candidates.append(p.iri)

				if s == owl.Thing:
					walk[i].append(f'owl:Thing')
				else:
					walk[i].append(f'<{s.iri}>')
			
		return walk
	
	def get_iri_list(self):
		iri_list = []
		class_list = list(self.onto.classes())
		for c in class_list: 
			iri_list.append(f'<{c.iri}>')
		return iri_list