'''

Chunking strategy:

Adapt recursive splitting such that it splits on headers and subheaders of recipes.
Because recipes are often broken up into several different sections, we want to chunk by section, 
and within sections, recursive split on paragraphs or sentences.

These sub-chunks should be tied in key-value pairs with their key being the header or subheader under which they fall.

This opens up the realm for elastic searching bringing up relevant headers and subheaders, then similarity comparison diving deeper

Should I ask users first what "realm" their question will fall under?
- i.e. ingredients, general cooking tips, recipes, cutting styles, etc

Ingredients should be more BM25, cooking styles and questions can be similarity
 
--> this can point the rag in the right neighborhood and then narrow to a street.

*All chunks should be tied to a subheader or header, and also the actual header / recipe title that it belongs to.
 - think of recipes as a hierarchical tree, with the header / recipe title being the root!!!!
 - each node is a subheader
 - Leaves should be the actual text blocks?

 What if, for headers, and subheaders, i use that Doc technique where I have AI add similar words to it
 so that it catches more queries

'''

def recipe_chunker(text, context_limit = 512):
    