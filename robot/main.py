from words2contact import Conv2Contact
import rospy
import cv2

if __name__ == "__main__":

    rospy.init_node('PointGenerator', anonymous=True)

    conv2contact = Conv2Contact(use_gpt=True)
    # conv2contact.test_llms("information_retrieval")
    # exit()

    try:
        rospy.spin()
    except KeyboardInterrupt:
        print("Shutting down")
    cv2.destroyAllWindows()
