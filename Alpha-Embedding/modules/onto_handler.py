# -------------------------------------------------------------------------------
# NAME:    Ontology handler
# PURPOSE: Parse an ontology and create the information needed for alpha embedding
# CREATOR: Vladimir Zhurov
# -------------------------------------------------------------------------------

from owlready2 import *
import sqlite3
import json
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



	def get_all_classes(self):
		classes = ["owl:Thing"]
		
		if self.onto_name == "hp.owl":
			valid_prefix = ("http://purl.obolibrary.org/obo/HP",)
			classes = []
		elif self.onto_name == "po.owl":
			valid_prefix = ("http://purl.obolibrary.org/obo/BFO_", "http://purl.obolibrary.org/obo/PO_", "http://purl.obolibrary.org/obo/NCBITaxon_", "http://purl.obolibrary.org/obo/PATO_", "http://purl.obolibrary.org/obo/OBI_", "http://purl.obolibrary.org/obo/GO_", "http://purl.obolibrary.org/obo/UBERON_",)
			classes = []
		elif self.onto_name == "ido.rdf":
			valid_prefix = ("",)
			classes = [f'{owl.Thing.iri}']
		else:
			valid_prefix = ("",)	
		
		check_list = list(owl.Thing.subclasses())
		while len(check_list) > 0:
			c = check_list.pop()
			check_list += c.subclasses()
			if not c.deprecated and str(c.iri).startswith(valid_prefix):
				classes.append(f'{c.iri}')

		classes = list(set(classes))
		return classes