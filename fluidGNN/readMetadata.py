import os
import json


#Διαβασμα αρχειου metadata.json
def readUtiliyData(dataPath: str,
                  utilityFile: str = "metadata.json"):
 


  with open(os.path.join(dataPath, utilityFile), 'rt') as fp:
    metadata = json.loads(fp.read())

  return metadata
