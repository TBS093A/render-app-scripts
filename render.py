import os
import sys, getopt
dir_path = os.path.dirname(os.path.realpath(__file__))
sys.path.append(dir_path)
sys.path.append(dir_path + '/scripts/')

help_doc = """render.py - customized rendering script for automatization blender processes

    -u --user-id                    id of user which request render
    -r --render-path                path to render directory includes render name (after parsing it's looks like that):

        '{absolute_path_to_all_renders_dir}/{user_id}/{render_name}/{render_properties}.png'

    -c --callback-address           address to callback endpoint for sending render status (logs) or exceptions
    -t --render-type                defines render strategy type:

        'Image' - single image render
        'Animation' - animation render

    -d --render-device              defines render device:

        'CPU' - render on CPU
        'GPU' - render on GPU

    -b --transparent-background     defines image background transparency:

        1 - transparent
        0 - not transparent

    -m --color-mode                 defines image color mode:

        'RGBA' - color image with alpha channel
        'RGB' - color image without alpha channel 
    
    -x --resolution-x               defines resolution width (X)
    -y --resolution-y               defines resolution height (Y)
    -k --custom-keyframe            (optional) allows choice of custom keyframe for image render or animation render start point
    -a --custom-camera              (optional) defines which existing camera will be used for render (by id)
"""


try:
    from scripts.blender import Render
except Exception as error:
    print(help_doc)
    print(error)
    sys.exit(2)

def main(argv):
    user_id = None
    render_path = None
    callback_address = None
    kwargs = {
        'resolution': [0, 0],
    }
    try:
        opts, args = getopt.getopt(argv, "hu:r:c:t:d:b:m:x:y:k:a:", ["user_id=", "render_path=", "callback_address=", "render_type=", "render_device=", "transparent_background=", "color_mode=", "resolution_x=", "resolution_y=", "custom_keyframe=", "custom_camera="])
    except getopt.GetoptError:
        print(help_doc)
        sys.exit(2)
    for opt, arg in opts:
        if opt == '-h':
            print(help_doc)
            sys.exit()
        if opt in ("-u", "--user-id"):
            user_id = int(arg)
        if opt in ("-r", "--render-path"):
            render_path = arg
        if opt in ("-c", "--callback_-address"):
            callback_address = arg
        if opt in ("-t", "--render-type"):
            kwargs['render_type'] = arg
        if opt in ("-d", "--render-device"):
            kwargs['render_device'] = arg
        if opt in ("-b", "--transparent-background"):
            kwargs['transparent_background'] = bool(int(arg))
        if opt in ("-m", "--color-mode"):
            kwargs['color_mode'] = arg
        if opt in ("-x", "--resolution-x"):
            kwargs['resolution'][0] = int(arg)
        if opt in ("-y", "--resolution-y"):
            kwargs['resolution'][1] = int(arg)
        if opt in ("-k", "--custom-keyframe"):
            if arg != None and arg != '':
                kwargs['custom_keyframe'] = int(arg)
        if opt in ("-a", "--custom-camera"):
            if arg != None and arg != '':
                kwargs['custom_camera'] = int(arg)
    
    kwargs['resolution'] = tuple(kwargs['resolution'])

    try:
        render = Render(
            user_id = user_id,
            render_path = render_path,
            callback_address = callback_address,
            **kwargs
        )
        render.render()
    except Exception as error:
        print(error)
        sys.exit(2)

if __name__ == "__main__":
    main(sys.argv[1:])
