import cv2


def scale_image(image, scale_percent):
    """
    scale_image
    """
    # Get the dimensions of the original image
    original_height, original_width = image.shape[:2]

    # Calculate new dimensions
    new_width = int(original_width * scale_percent / 100)
    new_height = int(original_height * scale_percent / 100)
    new_dimensions = (new_width, new_height)

    # Resize the image
    resized_image = cv2.resize(image, new_dimensions, interpolation=cv2.INTER_AREA)
    return resized_image


def display_scaled(image, scale_percent, view='Image', blocking=False):
    """
    display_scaled
    """
    cv2.imshow(view, scale_image(image, scale_percent))
    if blocking:
        cv2.waitKey(0)
        cv2.destroyAllWindows()
