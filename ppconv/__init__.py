"""pp-conv: the pic2chp and pic2mxl converters as one long-running REST service.

The vision model stays loaded in llama-server between requests, so a conversion does not pay
for starting the server and loading the model every time.
"""

VERSION = "0.1.0"
