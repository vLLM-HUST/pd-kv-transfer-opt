from ride.sdk import PythonControllerAdapter


class Adapter(PythonControllerAdapter):
    role = "ppd"
    module = "ride_ppd.controller"
