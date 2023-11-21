import sys
import os
import requests
import datetime


class Render():
    """
    Rendering functionality for scripts (blender usage)
    """

    rendering_startegies = {
        "Image": { "write_still": True },
        "Animation": { "animation": True },
    }

    slash = chr(92)

    def __init__(
        self,
        user_id: int,
        render_path: str,
        callback_address: str,
        render_type: str = "Image",
        render_device: str = "CPU",
        transparent_background: bool = True,
        color_mode: str = 'RGBA',
        resolution: tuple = (0, 0),
        custom_keyframe: int = 0,
        custom_camera: int = 0
    ):
        """
        render by parameters:

        `user_id` - id of user which request render

        `render_path` - path to render directory includes render name (after parsing it's looks like that):

            '{absolute_path_to_all_renders_dir}/{user_id}/{render_name}/{render_properties}.png'

        `callback_address` - address to callback endpoint for sending render status (logs) or exceptions

        `render_type` - defines render strategy type:

            'Image' - single image render
            'Animation' - animation render

        `render_device` - defines render device:

            'CPU' - render on CPU
            'GPU' - render on GPU

        `transparent_background` - defines image background transparency:

            True - transparent
            False - not transparent

        `color_mode` - defines image color mode:

            'RGBA' - color image with alpha channel
            'RGB' - color image without alpha channel

        `resolution` - defines image resolution:

            (0,0) - where first value is width (X) and second is height (Y)

        `custom_keyframe` - (optional) allows choice of custom keyframe for image render or animation render start point

        `custom_camera` - (optional) defines which existing camera will be used for render (by id)
        """
        self.all_parameters = {
            "user_id": user_id,
            "render_path": render_path,
            "callback_address": callback_address,
            "render_type": render_type,
            "render_device": render_device,
            "transparent_background": transparent_background,
            "color_mode": color_mode,
            "resolution": resolution,
            "custom_keyframe": custom_keyframe,
            "custom_camera": custom_camera,
        }

        self.callback_address = callback_address
        self.render_type = render_type
        self.render_path = render_path 

        try:
            import bpy
            self.scene = bpy.context.scene

            bpy.context.scene.render.film_transparent = transparent_background
            bpy.context.scene.render.image_settings.color_mode = color_mode

            self.cameras = [ camera for camera in bpy.data.objects if camera.type == 'CAMERA' ]
        except Exception as error:
            self.__send_callback_request(
                payload = { "error": f'{ datetime.datetime.now() } | Error At Setting Up: "{ error }", by parameters: "{ self.all_parameters }"' }
            )

        if int(resolution[0]) != 0 and int(resolution[1]) != 0:
            self.scene.render.resolution_x = int(resolution[0])
            self.scene.render.resolution_y = int(resolution[1])
            self.resolution = resolution
        else:
            self.resolution = ( 
                self.scene.render.resolution_x,
                self.scene.render.resolution_y
            )

        if len(self.cameras) > custom_camera:
            self.scene.camera = self.cameras[int(custom_camera)]
            slef.camera_id = custom_camera
        else:
            self.scene.camera = self.cameras[0]
            self.camera_id = 0
        
        self.scene.frame_set(int(setID))

    @classmethod
    def render(self):
        self.scene.render.filepath = self.__set_render_path_and_name(
            self.render_path
        )
        try:
            self.__send_callback_request(
                payload = { "info": f'{ datetime.datetime.now() } | Start Rendering, by parameters: "{ self.all_parameters }"' }
            )
            bpy.ops.render.render(self.rendering_startegies[self.render_type])
            self.__send_callback_request(
                payload = { "info": f'{ datetime.datetime.now() } | End Rendering, by parameters: "{ self.all_parameters }"' }
            )
        except Exception as error: 
            self.__send_callback_request(
                payload = { "error": f'{ datetime.datetime.now() } | Error At Rendering: "{ error }", by parameters: "{ self.all_parameters }"' }
            )
            self.__send_callback_request(
                payload = { "info": f'{ datetime.datetime.now() } | End Rendering, by error: "{ error }"' }
            )

    @classmethod
    def __set_render_path_and_name(self):
        string = ""
        for parameter_name, parameter_value in self.all_parameters.items():
            string += f'{ parameter_name }.{ parameter_value }_'
        string = string[0:-1]
        return os.path.dirname(self.render_path) + self.slash + string

    @classmethod
    def __send_callback_request(self, payload: dict[str, str]):
        for payload_key, payload_value in payload.items():
            print(payload_value)
        request = None
        try:
            request = requests.post(
                self.callback_address,
                auth=(),
                headers={},
                data=payload,
            )
        except Exception as error:
            error_message = f'{ datetime.datetime.now() } | Error At Request: "{ error }", used payload: "{ payload }"'
            print(error_message)
            raise error 
