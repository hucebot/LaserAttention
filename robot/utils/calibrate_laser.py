import rospy
import cv2
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

class CameraViewer:
    def __init__(self):
        rospy.init_node('camera_viewer', anonymous=True)
        self.bridge = CvBridge()
        self.image_sub = rospy.Subscriber('/tiago_right_camera/color/image_raw', Image, self.image_callback)
        rospy.loginfo("Camera Viewer Node Started")

    def image_callback(self, msg):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            height, width, _ = cv_image.shape
            center_x, center_y = width // 2, height // 2
            
            # Draw a cross in the center
            cross_size = 20
            color = (0, 255, 0)  # Green
            thickness = 2
            cv2.line(cv_image, (center_x - cross_size, center_y), (center_x + cross_size, center_y), color, thickness)
            cv2.line(cv_image, (center_x, center_y - cross_size), (center_x, center_y + cross_size), color, thickness)
            
            cv2.imshow("Camera Feed", cv_image)
            cv2.waitKey(1)
        except Exception as e:
            rospy.logerr("Error processing image: %s", str(e))

    def run(self):
        rospy.spin()
        cv2.destroyAllWindows()

if __name__ == '__main__':
    viewer = CameraViewer()
    viewer.run()