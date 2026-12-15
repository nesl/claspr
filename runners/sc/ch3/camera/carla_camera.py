import params

from objects.objects import Transform, Location, Rotation, DepthCameraSetup
from objects.frames import CameraFrame, DepthFrame

class CarlaCamera:
    
    def __init__(self, world, vehicle, camera_setup):

        self._camera_setup = camera_setup

        # Install the camera.
        camera_blueprint = world.get_blueprint_library().find(camera_setup.camera_type)
        camera_blueprint.set_attribute('image_size_x', str(camera_setup.width))
        camera_blueprint.set_attribute('image_size_y', str(camera_setup.height))
        camera_blueprint.set_attribute('fov', str(camera_setup.fov))
        
        if params.simulator_camera_frequency == -1:
            camera_blueprint.set_attribute('sensor_tick', '0.0')
        else:
            camera_blueprint.set_attribute('sensor_tick', str(1.0 / params.simulator_camera_frequency))

        transform = camera_setup.get_transform().as_simulator_transform()

        self._camera = world.spawn_actor(camera_blueprint,
                                         transform,
                                         attach_to=vehicle)

        self._latest_image = None
        self._latest_frame_number = -1
        self._processed_images = {}

        # Register the callback on the camera.
        self._camera.listen(self.process_images)

    def process_images(self, simulator_image):
        transform = Transform(Location(1.3, 0.0, 1.8), Rotation(pitch=-15))
        depth_camera_setup = DepthCameraSetup('depth_center_camera',
                                    params.camera_image_width,
                                    params.camera_image_height, transform,
                                    params.camera_fov)

        """Invoked when an image is received from the simulator."""
        import time as _t
        _t0 = _t.time()
        game_time = int(simulator_image.timestamp * 1000)
        if self._camera_setup.camera_type == 'sensor.camera.rgb':
            frame = CameraFrame.from_simulator_frame(simulator_image, self._camera_setup)
        elif self._camera_setup.camera_type == 'sensor.camera.depth':
            frame = DepthFrame.from_simulator_frame(simulator_image, depth_camera_setup)
        self.cb_arrival = _t0                   # CLASPR: wall time the callback started (raw data arrived)
        self.cb_conv_ms = (_t.time() - _t0) * 1000   # conversion time inside the callback
        self._latest_image = frame
        self._latest_frame_number = simulator_image.frame
        self._latest_time_s = simulator_image.timestamp
    
    def get_processed_image(self, game_time, frame_number=None, timeout=2.0):
        # CLASPR: Ch3 returned whatever image arrived last (can be the previous tick's).
        # When frame_number is given, wait for the image of that tick.
        if frame_number is not None:
            import time as _t
            end = _t.time() + timeout
            while getattr(self, '_latest_frame_number', -1) < frame_number and _t.time() < end:
                _t.sleep(0.001)
        return self._latest_image 
        #return self._processed_images[game_time]
