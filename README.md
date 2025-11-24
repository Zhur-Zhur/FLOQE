# FLOQE
Fuzzy Logic Ontology Query Embeddings

This is the repository for the code to run the experiements in our paper (Fuzzy Ontology Embeddings and Visual Query Building for Ontology Exploration).

The repository is split into two sections 'Alpha-embedding' and 'FALCON-embedding'. Within the sections are saved results for the experiements used in the paper, in the form '(save) *'. These results can be used to recreate the figures and values by removing the '(save) ' prefix and running the relevent parts of the code.

## Requirements
- Python 
	* python == 3.12.3 (minimum)
	* jupyter

- Others
    * groovy == 4.0.0
    * JVM == 1.8.0_333
	
Each notebook includes installation for required libraries.

## Setup
- Start jupyter notebook
	> jupyter notebook --port=8080

- Create the following folder structure:
	- ./results
	- ./tmp
	- ./ontologies
	- ./ontologies/{onto_name}
	- ./ontologies/{onto_name}/world
	- ./ontologies/{onto_name}/emb
	- ./ontologies/{onto_name}/chromadb_database

- Add the following files:
	- ./ontologies/{onto_name}/{onto_name}.owl
	- ./ontologies/{onto_name}/{onto_name}_TBox.txt

 - In order to create the {onto_name}_TBox.txt file:
	> cd setup
	> groovy ./GetTBox.groovy ./{onto_name}.owl > ./{onto_name}_TBox.txt

 - Some ontologies may require their format to be .rdf
 
 - FALCON embeddings for IDO and PO are present. Some of PO's embeddings are split, code in PO_FALCON_embedding_tests.ipynb will recombine them.

## Attribution
- Model code and ontology TBox generator is based and sourced from FALCON:
	- https://github.com/lilv98/FALCON
	- https://arxiv.org/abs/2208.07628

- Owlready2 is used for some ontology parsing
	- Lamy JB. Owlready: Ontology-oriented programming in Python with automatic classification and high level constructs for biomedical ontologies. Artificial Intelligence In Medicine 2017;80:11-28
	
- Pizza Ontology
	- https://protege.stanford.edu/ontologies/pizza/pizza.owl
	
- Infectious Disease Ontology
	- https://www.ebi.ac.uk/ols4/ontologies/ido
	
- Plant Ontology
	- https://github.com/Planteome/plant-ontology

- Human Phenotype Ontology
    - https://hpo.jax.org/