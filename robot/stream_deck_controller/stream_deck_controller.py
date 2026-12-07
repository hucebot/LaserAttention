#!/usr/bin/env python3

import os
import rospy
import yaml
from std_msgs.msg import Bool
from PIL import Image, ImageDraw, ImageFont, ImageColor
from StreamDeck.DeviceManager import DeviceManager
from StreamDeck.ImageHelpers import PILHelper

class StreamDeckController:
    def __init__(self):
        rospy.init_node('stream_deck_controller', anonymous=False)
        self.exit_loop = False
        self.rate = rospy.Rate(10)

        self.key_width = 100
        self.key_height = 100
        self.color_text = "#000000"

        self.buttons = {}
        self.load_config()

        self.speak_pub = rospy.Publisher('/streamdeck/speak', Bool, queue_size=1)
        self.init_words_to_contact_pub = rospy.Publisher('/streamdeck/init_words_to_contact', Bool, queue_size=1)

        try:
            # IF MORE THAN TWO STREAM DECKS ARE CONNECTED, USE THE SECOND ONE
            if len(DeviceManager().enumerate()) > 1:
                self.stream_deck = DeviceManager().enumerate()[1]
                rospy.logwarn("More than one streamdecks where found using the second one.")
            else:
                self.stream_deck = DeviceManager().enumerate()[0]

            self.stream_deck.open()
            self.stream_deck.reset()
            self.stream_deck.set_brightness(100)
        except IndexError:
            rospy.logerr("No Stream Deck found.")
            quit()

        self.assets_path = os.path.join("/code/stream_deck_controller/assets/")
        self.font = ImageFont.truetype(os.path.join(self.assets_path, 'Roboto-Regular.ttf'), 14)
        self.background_image = Image.new("RGB", (self.key_width, self.key_height), color=ImageColor.getrgb("#000000"))

        self.initialize_buttons()
        self.stream_deck.set_key_callback(self.on_key_change)
        rospy.on_shutdown(self.shutdown_callback)
        self.main_loop()

    def load_config(self):
        config_path = os.path.join(os.path.dirname(__file__), 'buttons.yaml')
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        for btn in config['buttons']:
            self.buttons[btn['position']] = btn

    def shutdown_callback(self):
        self.exit_loop = True

    def main_loop(self):
        while not self.exit_loop:
            self.rate.sleep()
        self.stream_deck.set_brightness(0)
        self.stream_deck.close()

    def on_key_change(self, deck, key, state):
        if key not in self.buttons:
            return

        btn = self.buttons[key]
        if state and btn.get('on_press', False):
            self.create_button(key, btn['name'], btn['color_active'])
            self.publish_action(btn['type'], True)
        elif not state and btn.get('on_release', False):
            self.create_button(key, btn['name'], btn['color_inactive'])
            self.publish_action(btn['type'], False)
        else:
            self.create_button(key, btn['name'], btn['color_inactive'])

    def publish_action(self, action_type, value):
        if action_type == "speak":
            self.speak_pub.publish(Bool(data=value))
        elif action_type == "init_words_to_contact" and value:
            self.init_words_to_contact_pub.publish(Bool(data=value))

    def create_button(self, position, label, background_color):
        image = self.background_image.copy()
        label = label.upper()

        draw = ImageDraw.Draw(image)
        draw.rectangle([(0, 0), (self.key_width, self.key_height)], fill=ImageColor.getrgb(background_color))

        # Prepare multi-line label
        words = label.split(" ")
        max_words_per_line = 2
        grouped_lines = [' '.join(words[i:i + max_words_per_line]) for i in range(0, len(words), max_words_per_line)]

        # Measure text block
        line_sizes = [self.font.getbbox(line) for line in grouped_lines]
        line_heights = [(bbox[3] - bbox[1]) for bbox in line_sizes]
        line_widths = [(bbox[2] - bbox[0]) for bbox in line_sizes]
        total_text_height = sum(line_heights)

        y_offset = (self.key_height - total_text_height) // 2

        for i, line in enumerate(grouped_lines):
            w = line_widths[i]
            h = line_heights[i]
            x = (self.key_width - w) // 2
            draw.text((x, y_offset), line, fill=ImageColor.getrgb(self.color_text), font=self.font)
            y_offset += h

        key_image = PILHelper.to_native_format(self.stream_deck, image)
        self.stream_deck.set_key_image(position, key_image)

    def initialize_buttons(self):
        for position, btn in self.buttons.items():
            self.create_button(position, btn['name'], btn.get('color_inactive', "#aaaaaa"))

if __name__ == '__main__':
    StreamDeckController()
